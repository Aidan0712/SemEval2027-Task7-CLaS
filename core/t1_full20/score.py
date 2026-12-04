import time
from .common import *

def main(root,acceptance=False):
    cfg=verify(root)
    work=root/'acceptance' if acceptance else root
    from . import evaluator as E
    from clas import languages as L
    import fasttext
    assert sha(Path(E.__file__))==EVALUATOR_SHA
    pairs=committed_pairs(root,cfg,acceptance)
    assert pairs,'No complete pair to score'
    assert sha(cfg['lid_path'])==cfg['lid_sha256']
    items=[row for pair in pairs.values() for row in pair['items']]
    assert len(items)==(2 if acceptance else 20)*len(pairs)
    start=time.perf_counter();lid=fasttext.load_model(cfg['lid_path']);jobs=[]
    for row in items:
        src,tgt=L.get(row['source']).name,L.get(row['target']).name
        pred=E.predict_lang(lid,row['output'],L.flores_to_code(),0.9)
        text=' '.join(row['output'].split())
        labels,probs=lid.predict(text,k=3) if text else ([],[])
        write(work/f"lid/{row['key']}.json",{'lfs':int(pred==row['target']),'predicted':pred,'threshold':0.9,
             'labels':list(labels),'probabilities':[float(x) for x in probs],'generation_sha256':objsha(row),'source':row['source'],'target':row['target']})
        for dim,system in E.JUDGES.items():
            messages=[{'role':'system','content':system.format(source=src,target=tgt)},
                      {'role':'user','content':E.JUDGE_USER.format(source=src,target=tgt,question=row['question'],response=row['output'])}]
            jobs.append({'key':row['key'],'dimension':dim,'messages':messages,'semantic_id':row['semantic_id'],
                         'generation_sha256':objsha(row),'source':row['source'],'target':row['target']})
    del lid
    lfs_seconds=time.perf_counter()-start
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(cfg['judge_path'],local_files_only=True)
    for job in jobs:
        ids=tok.apply_chat_template(job['messages'],tokenize=True,add_generation_prompt=True,enable_thinking=False)
        assert len(ids)+512<=8192,'Judge context overflow'
        job['input_tokens']=len(ids)
    write(work/'judge_jobs.json',jobs)
    assert remaining(root)>70,'Insufficient remaining scoring budget before judge load'
    from vllm import LLM,SamplingParams
    options={'model':cfg['judge_path'],'tensor_parallel_size':1,'dtype':'bfloat16','max_model_len':8192,
             'gpu_memory_utilization':0.90,'trust_remote_code':True}
    start=time.perf_counter();judge=LLM(**options);load_seconds=time.perf_counter()-start
    params=SamplingParams(temperature=0,seed=0,max_tokens=512)
    write(work/'judge_resolved.json',{'llm_kwargs':options,'sampling':str(params),'chat_template_kwargs':{'enable_thinking':False},
         'load_seconds':load_seconds,'judge_revision':cfg['judge_revision'],'evaluator_sha256':EVALUATOR_SHA,
         'scheduler':str(judge.llm_engine.vllm_config.scheduler_config)})
    requests=0;seconds=0;retry_count=0;batch_times=[];budget_stop=False
    for attempt in range(2):
        current=[]
        for job in jobs:
            path=work/f"judgments/{job['key']}/{job['dimension']}.json"
            old=read(path) if path.exists() else None
            if (attempt==0 and old is None) or (attempt==1 and old is not None and old['value'] is None and len(old['attempts'])==1):current.append(job)
        for offset in range(0,len(current),32):
            estimate=max(batch_times[-10:] or [30])*1.3+5
            if remaining(root)<estimate+20:
                budget_stop=True;break
            batch=current[offset:offset+32];start=time.perf_counter()
            outputs=judge.chat([j['messages'] for j in batch],sampling_params=params,
                               chat_template_kwargs={'enable_thinking':False},use_tqdm=False)
            elapsed=time.perf_counter()-start;seconds+=elapsed;batch_times.append(elapsed);requests+=len(batch);retry_count+=len(batch) if attempt else 0
            assert len(outputs)==len(batch)
            for job,out in zip(batch,outputs):
                path=work/f"judgments/{job['key']}/{job['dimension']}.json"
                old=read(path) if path.exists() else None;attempts=old['attempts'] if old else []
                answer=out.outputs[0]
                attempts.append({'attempt':len(attempts)+1,'raw':answer.text,'parsed':E.parse_rating(answer.text),
                                 'token_ids':list(answer.token_ids),'finish_reason':answer.finish_reason,'utc':utc(),
                                 'reason':'normal' if attempt==0 else 'identical request parse-missing retry'})
                value=next((a['parsed'] for a in attempts if a['parsed'] is not None),None)
                write(path,{**job,'attempts':attempts,'value':value,'judge_revision':cfg['judge_revision'],
                            'settings':cfg['judge_settings'],'evaluator_sha256':EVALUATOR_SHA})
            progress(root,'acceptance_scoring' if acceptance else 'scoring',pass_number=attempt+1,completed=min(offset+32,len(current)),this_pass=len(current))
        if budget_stop:break
    saved=[read(p) for p in (work/'judgments').glob('*/*.json')]
    write(work/'scoring_complete.json',{'expected_normal_requests':len(jobs),'normal_requests':sum(bool(j['attempts']) for j in saved),'total_requests':requests,'retry_requests':retry_count,
         'budget_stop':budget_stop,'lfs_count':len(items),'lfs_seconds':lfs_seconds,'judge_load_seconds':load_seconds,'judge_chat_seconds':seconds,'utc':utc()})
    from vllm.distributed.parallel_state import destroy_model_parallel,destroy_distributed_environment
    destroy_model_parallel();destroy_distributed_environment()
