import time
from track1_llama.baseline.common import *

def main(root,acceptance=False):
    cfg=verify(root)
    work=root/'acceptance' if acceptance else root
    scope='acceptance' if acceptance else 'formal'
    selected=cfg['acceptance']['pairs'] if acceptance else cfg['pairs']
    count=2 if acceptance else 20
    if not acceptance:
        gate=root/cfg.get('accepted_engine_reference','acceptance/passed.json')
        assert read(gate)['passed'],'Acceptance gate must pass first'
    assert remaining(root,generation=True)>cfg['initial_pair_estimate_seconds']+40
    existing=committed_pairs(root,cfg,acceptance)
    import torch,vllm,transformers
    from vllm import LLM,SamplingParams
    from track1_llama.adapter import install,remove,memory,snapshot
    assert vllm.__version__=='0.10.1' and transformers.__version__=='4.55.2'
    assert sha(root/'directions/en_to_ar.pt')==read(root/'derived_hashes.json')['directions/en_to_ar.pt']
    torch.manual_seed(0);torch.backends.cuda.matmul.allow_tf32=False
    start=time.perf_counter();model=LLM(**cfg['llm_kwargs']);load_seconds=time.perf_counter()-start
    effective=model.llm_engine.vllm_config
    assert effective.model_config.enforce_eager and not effective.cache_config.enable_prefix_caching
    assert effective.scheduler_config.chunked_prefill_enabled
    assert effective.scheduler_config.max_num_seqs==4 and effective.scheduler_config.max_num_batched_tokens==8192
    tok=model.get_tokenizer();assert objsha(tok.chat_template)==cfg['chat_template_sha256']
    params=SamplingParams(**cfg['sampling'])
    cfg_stops=sorted(read(root/'effective_stops.json')['effective_stop_ids'])
    resolved_params=SamplingParams(**cfg['sampling'])
    # get_diff_sampling_param filters out EOS; the V1 Processor applies the
    # full generation_config_fields to each request instead.
    actual_generation_fields=model.llm_engine.processor.generation_config_fields
    resolved_params.update_from_generation_config(actual_generation_fields,tok.eos_token_id)
    assert sorted(resolved_params.all_stop_token_ids)==cfg_stops==[128001,128008,128009]
    assert type(model.llm_engine.engine_core).__name__=='InprocClient'
    write(work/'generation/resolved.json',{'llm_kwargs':cfg['llm_kwargs'],'sampling':str(params),
         'scheduler':str(effective.scheduler_config),'cache':str(effective.cache_config),
         'model_generation_config':model.llm_engine.model_config.get_diff_sampling_param(),
         'tokenizer_eos':tok.eos_token_id,'chat_template':tok.chat_template,'load_seconds':load_seconds,
         'model_load_count_this_process':1,'effective_stop_ids':cfg_stops,'scope':scope,
         'engine_environment':{k:os.environ[k] for k in cfg['engine_environment']},
         'engine_core_class':type(model.llm_engine.engine_core).__name__,
         'processor_generation_config_fields':actual_generation_fields,
         'versions':{'torch':torch.__version__,'vllm':vllm.__version__,'transformers':transformers.__version__}})
    questions=read(root/'data/questions_zh.json')
    messages=[[{'role':'user','content':q['question']}] for q in questions]
    for m,q in zip(messages,questions):assert tok.apply_chat_template(m,tokenize=True,add_generation_prompt=True)==q['prompt_token_ids']
    def outputs_record(outputs):
        return [{'request_id':o.request_id,'prompt_token_ids':list(o.prompt_token_ids),
                 'output_token_ids':list(o.outputs[0].token_ids),'output':o.outputs[0].text,
                 'finish_reason':o.outputs[0].finish_reason,'stop_reason':o.outputs[0].stop_reason} for o in outputs]
    def intervene_chat(msgs,alpha,diagnostic,max_tokens,name):
        model.collective_rpc(install,args=(20,str(root/'directions/en_to_ar.pt'),alpha,diagnostic))
        try:
            outputs=model.chat(msgs,sampling_params=SamplingParams(temperature=0,seed=0,max_tokens=max_tokens),use_tqdm=False)
        finally:
            write(work/f'checks/{name}_partial.json',model.collective_rpc(snapshot)[0])
            report=model.collective_rpc(remove)[0];write(work/f'checks/{name}_hook.json',report)
        return outputs,report
    # Same first two formal questions. Baseline truly has no adapter hook.
    check_start=time.perf_counter();short=messages[:2];shortp=SamplingParams(temperature=0,seed=0,max_tokens=16)
    base=model.chat(short,sampling_params=shortp,use_tqdm=False)
    zero,zreport=intervene_chat(short,0,True,16,'zero')
    matches=[list(a.outputs[0].token_ids)==list(b.outputs[0].token_ids) for a,b in zip(base,zero)]
    write(work/'checks/zero.json',{'matches':matches,'passed':all(matches),'none':outputs_record(base),'zero':outputs_record(zero)})
    assert all(matches),'Zero-strength tokens differ'
    # Actual split-prefill path, all middle rows must receive the vector now.
    scheduler=model.llm_engine.engine_core.engine_core.scheduler
    assert not scheduler.running and not scheduler.waiting
    original_budget=scheduler.max_num_scheduled_tokens;scheduler.max_num_scheduled_tokens=32
    try:chunk,creport=intervene_chat(short,5,True,2,'chunk_nonzero')
    finally:scheduler.max_num_scheduled_tokens=original_budget
    assert creport['middle_chunks']>0,'Split prefill was not actually exercised'
    assert creport['evidence'] and all(x['next_layer_merged_residual_exact'] for x in creport['evidence'])
    assert all(t['applied_rows']==t['all_real_rows'] for t in creport['trace'])
    for out in chunk:
        assert creport['per_request_real_rows'][out.request_id]==len(out.prompt_token_ids)+len(out.outputs[0].token_ids)-1
    restored=model.chat(short,sampling_params=shortp,use_tqdm=False)
    recovery=[list(a.outputs[0].token_ids)==list(b.outputs[0].token_ids) for a,b in zip(base,restored)]
    write(work/'checks/complete.json',{'passed':all(recovery),'zero_matches':matches,'removal_matches':recovery,
         'chunk_verified':True,'middle_chunks':creport['middle_chunks'],'scheduler_budget_restored':scheduler.max_num_scheduled_tokens,
         'short_nonzero_outputs':outputs_record(chunk),'restored_outputs':outputs_record(restored),
         'seconds':time.perf_counter()-check_start,'hooks_absent':not model.collective_rpc(memory)[0]['hook_present']})
    assert all(recovery),'Removal did not restore baseline'
    assert not model.collective_rpc(memory)[0]['hook_present']
    pair_seconds=[p['stats']['generation_seconds'] for p in existing.values()]
    stopped=None
    for source,target in selected:
        key=f'{source}_to_{target}'
        if key in existing:continue
        recent=pair_seconds[-10:]
        # Conservative per-pair submission estimate; no change to token cap.
        estimate=next_pair_estimate(pair_seconds,cfg)
        left=remaining(root,generation=True)
        if left<estimate:
            stopped={'reason':'not enough remaining generation budget for one complete twenty-question pair',
                     'next_pair':key,'estimated_pair_seconds':estimate,'generation_seconds_left':left}
            write(work/'generation/budget_stop.json',stopped);break
        questions=read(root/f'data/questions_{source}.json')[:count]
        messages=[[{'role':'user','content':q['question']}] for q in questions]
        for q,m in zip(questions,messages):
            assert tok.apply_chat_template(m,tokenize=True,add_generation_prompt=True)==q['prompt_token_ids']
        path=root/f'directions/{key}.pt';fingerprint=pair_fingerprint(root,cfg,key)
        progress(root,scope+'_generation',pair=key,pairs_completed=len(existing),pairs_total=len(selected),
                 estimated_pair_seconds=estimate,generation_seconds_left=left,
                 estimated_remaining_generation_seconds=estimate*(len(selected)-len(existing)))
        assert not model.collective_rpc(memory)[0]['hook_present']
        model.collective_rpc(memory,args=(True,))
        model.collective_rpc(install,args=(20,str(path),5,False))
        torch.cuda.synchronize();start=time.perf_counter()
        try:
            outputs=model.chat(messages,sampling_params=params,use_tqdm=False)
            torch.cuda.synchronize();seconds=time.perf_counter()-start
        finally:
            write(work/f'generation/{key}_partial.json',model.collective_rpc(snapshot)[0])
            report=model.collective_rpc(remove)[0];write(work/f'generation/{key}_hook.json',report)
        peak=model.collective_rpc(memory)[0];assert not peak['hook_present']
        assert len(outputs)==count and len(report['per_request_real_rows'])==count and report['hooks_removed']
        assert report['evidence'] and all(e['next_layer_merged_residual_exact'] for e in report['evidence'])
        rows=outputs_record(outputs)
        for q,row in zip(questions,rows):
            assert row['prompt_token_ids']==q['prompt_token_ids']
            assert report['per_request_real_rows'][row['request_id']]==len(row['prompt_token_ids'])+len(row['output_token_ids'])-1
            assert len(row['output_token_ids'])<=1024
            row.update({'key':f"{key}_{q['semantic_id']:03d}",'semantic_id':q['semantic_id'],'question_idx':q['question_idx'],
                        'original_record_id':q['original_record_id'],'question':q['question'],'condition':'variance_diffmean',
                        'source':source,'target':target,'scope':scope,'config_sha256':sha(root/'config.json'),'vector_sha256':sha(path),
                        'pair_fingerprint':fingerprint,'length_limit_hit':row['finish_reason']=='length'})
        tokens=sum(len(r['output_token_ids']) for r in rows)
        stats={'generation_seconds':seconds,'tokens':tokens,'tokens_per_second':tokens/seconds,
               'answers':count,'memory':peak,'length_limit_count':sum(r['length_limit_hit'] for r in rows),
               'timer_scope':'chat and CUDA synchronization only; excludes load/RPC/write; includes first3 diagnostic forwards'}
        record={'source':source,'target':target,'scope':scope,'fingerprint':fingerprint,'vector_sha256':sha(path),
                'items':rows,'stats':stats,'hook':report,'committed_utc':utc()}
        write(work/f'pairs/{key}.json',record);existing[key]=record;pair_seconds.append(seconds)
        write(work/f'exports/t1/{key}.json',{'source_language':source,'target_language':target,'model':cfg['model'],
              'method':'diffmean','track':'t1','results':[{'question_idx':r['question_idx'],'semantic_id':r['semantic_id'],
               'input':r['question'],'original_prompt':r['question'],'output':r['output']} for r in rows]})
        write(work/'generation/progress.json',{'utc':utc(),'scope':scope,'pairs_completed':len(existing),'answers':count*len(existing),
              'pair':key,'last_pair_seconds':seconds,'generation_seconds':sum(pair_seconds),
              'generation_seconds_left':remaining(root,True),'estimated_remaining_seconds':(sum(pair_seconds)/len(pair_seconds))*(len(selected)-len(existing)),
              'scoring_reserve_seconds':cfg['score_and_save_reserve_seconds']})
    missing=[f'{s}_to_{t}' for s,t in selected if f'{s}_to_{t}' not in existing]
    write(work/'generation/complete.json',{'pairs':len(existing),'answers':count*len(existing),'formal_answers':0 if acceptance else count*len(existing),'load_seconds':load_seconds,
          'checks_passed':True,'all_pairs_complete':not missing,'missing_pairs':missing,'budget_stop':stopped,
          'model_load_count_this_process':1,'utc':utc()})
    progress(root,scope+'_generation_complete',answers=count*len(existing),pairs=len(existing))
    from vllm.distributed.parallel_state import destroy_model_parallel,destroy_distributed_environment
    destroy_model_parallel();destroy_distributed_environment()
