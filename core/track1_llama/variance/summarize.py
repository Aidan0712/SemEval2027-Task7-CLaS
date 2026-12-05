import collections,re
from track1_llama.baseline.common import *
def metrics(rows):
    values={d:[r['scores'][d]['value'] for r in rows] for d in ['lfs','or','lq']}
    valid={d:[x for x in vs if x is not None] for d,vs in values.items()}
    s={d:sum(vs)/((1 if d=='lfs' else 2)*len(vs)) if vs else 0 for d,vs in valid.items()}
    return {**s,'lss':harmonic(*s.values()),'hits':sum(values['lfs']),'n':len(rows),
        'valid_denominators':{d:len(v) for d,v in valid.items()},'missing':{d:len(rows)-len(v) for d,v in valid.items()},
        'missing_0_or_2_ranges':{d:[sum(v)/((1 if d=='lfs' else 2)*len(rows)),(sum(v)+(len(rows)-len(v))*(1 if d=='lfs' else 2))/((1 if d=='lfs' else 2)*len(rows))] for d,v in valid.items()}}
def flags(r):
    ids=r['output_token_ids'];grams=collections.Counter(tuple(ids[i:i+16]) for i in range(max(0,len(ids)-15)))
    text=r['output'];counts={name:len(re.findall(pattern,text)) for name,pattern in {
        'latin':r'[A-Za-z]','arabic':r'[\u0600-\u06ff]','devanagari':r'[\u0900-\u097f]','han':r'[\u4e00-\u9fff]'}.items()}
    native={'ar':'arabic','hi':'devanagari','en':'latin'}[r['target']]
    return {'length_limit':r['length_limit_hit'],'max_repeated_16token_ngram':max(grams.values(),default=0),
        'script_counts':counts,'mixed_script_flag':sum(n>=12 for n in counts.values())>=2,
        'target_script':native,'warning':'Script/repetition flags require manual review; names and code may be legitimate'}
def main(root):
    cfg=verify(root)
    from track1_llama.baseline import evaluator as E
    baseline=[];new=[];missing=[];anomalies=[]
    for r in read(root/'reference/baseline_index.json'):
        f=root/'baseline_files'/r['generation_path'];assert sha(f)==r['generation_file_sha256']
        row=next(x for x in read(f)['items'] if x['key']==r['key']);assert objsha(row)==r['generation_record_sha256']
        baseline.append({'key':r['key'],'pair':r['pair'],'semantic_id':r['semantic_id'],'row':row,'scores':r['scores']['supplemental_restored']})
    pairs=committed_pairs(root,cfg)
    for pair,p in pairs.items():
        assert p['hook']['hooks_removed'] and not p['hook']['pending']
        for r in p['items']:
            assert p['hook']['per_request_real_rows'][r['request_id']]==len(r['prompt_token_ids'])+len(r['output_token_ids'])-1
            old=next(x for x in baseline if x['key']==r['key'])
            assert all(r[k]==old['row'][k] for k in ['source','target','semantic_id','question','prompt_token_ids','original_record_id'])
            lidpath=root/f"lid/{r['key']}.json";lid=read(lidpath);assert lid['generation_sha256']==objsha(r)
            scores={'lfs':{'value':lid['lfs'],'protocol':'frozen_fasttext','path':lidpath.relative_to(root).as_posix(),'sha256':sha(lidpath)}}
            first={}
            for dim in ['or','lq']:
                path=root/f"judgments/{r['key']}/{dim}.json";j=read(path)
                assert j['generation_sha256']==objsha(r) and all(E.parse_rating(a['raw'])==a['parsed'] for a in j['attempts'])
                first[dim]=j['value'];value=j['value'];protocol='original_frozen_first_pass'
                sp=root/f"supplemental/{r['key']}/{dim}.json"
                if sp.exists():
                    sj=read(sp);assert value is None and sj['original_judgment_sha256']==sha(path)
                    path=sp;value=sj['value'];protocol=sj['protocol']
                scores[dim]={'value':value,'protocol':protocol,'path':path.relative_to(root).as_posix(),'sha256':sha(path)}
                if value is None:missing.append({'key':r['key'],'dimension':dim})
            new.append({'key':r['key'],'pair':pair,'semantic_id':r['semantic_id'],'row':r,'scores':scores,'frozen_first_pass':first})
    result={}
    for s,t in cfg['pairs']:
        pair=f'{s}_to_{t}';b=sorted([r for r in baseline if r['pair']==pair],key=lambda r:r['semantic_id']);v=sorted([r for r in new if r['pair']==pair],key=lambda r:r['semantic_id'])
        assert len(b)==len(v)==20 and [r['semantic_id'] for r in v]==list(range(1,21))
        bm=metrics(b);vm=metrics(v);assert all(abs(bm[d]-read(root/'reference/baseline_summary.json')['per_pair'][pair][d])<1e-12 for d in ['lfs','or','lq','lss'])
        result[pair]={'baseline':bm,'variance_diffmean':vm,
            'miss_to_hit':[x['semantic_id'] for x,y in zip(b,v) if x['scores']['lfs']['value']==0 and y['scores']['lfs']['value']==1],
            'hit_to_miss':[x['semantic_id'] for x,y in zip(b,v) if x['scores']['lfs']['value']==1 and y['scores']['lfs']['value']==0]}
    for method,records in [('baseline',baseline),('variance_diffmean',new)]:
        for record in records:
            f=flags(record['row']);record['flags']=f
            if f['length_limit'] or f['mixed_script_flag'] or f['max_repeated_16token_ngram']>=3:
                anomalies.append({'method':method,'key':record['key'],**f,'excerpt':record['row']['output'][:700]})
    summary={'complete':len(new)==100 and not missing,'pairs':result,'answers':len(new),'baseline_answers':len(baseline),
        'remaining_missing':missing,'normal_requests':read(root/'scoring_complete.json')['normal_requests'],
        'first_pass_missing':sum(r['frozen_first_pass'][d] is None for r in new for d in ['or','lq']),
        'new_length_limits':sum(r['flags']['length_limit'] for r in new),'new_empty':sum(not r['row']['output'].strip() for r in new),
        'comparison_scope':'same public validation IDs1-20, block20, alpha5; reused baseline; no generalization claim'}
    write(root/'per_question.json',{'baseline':baseline,'variance_diffmean':new});write(root/'summary.json',summary);write(root/'anomalies.json',anomalies)
    lines=['# 固定子集方差修正DiffMean对照','', '| 语言对 | 方法 | 命中 | LFS | OR | LQ | LSS |','|---|---|---:|---:|---:|---:|---:|']
    for pair,p in result.items():
        for method in ['baseline','variance_diffmean']:
            m=p[method];lines.append(f"| {pair} | {method} | {m['hits']}/20 | "+' | '.join(f"{100*m[d]:.2f}%" for d in ['lfs','or','lq','lss'])+' |')
        lines+=['',f"{pair} 未命中→命中ID：{p['miss_to_hit']}；命中→未命中ID：{p['hit_to_miss']}",'']
    (root/'comparison.md').write_text('\n'.join(lines),encoding='utf8')
    progress(root,'summary_complete',answers=len(new),missing=len(missing))
