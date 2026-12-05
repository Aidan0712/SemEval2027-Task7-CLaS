"""Offline summaries, explicit missing values, pair-first macro aggregation."""
import collections,re,csv,io
from .common import *

def aggregate(rows):
    n=len(rows)
    if not n:return None
    scores={d:sum(r[d] for r in rows)/n for d in ['lfs','or','lq']}
    scores['lss']=harmonic(*scores.values());scores['pairs']=n
    scores['valid_denominators']={d:sum(r['valid_denominators'][d] for r in rows) for d in ['lfs','or','lq']}
    scores['missing']={d:sum(r['missing'][d] for r in rows) for d in ['lfs','or','lq']}
    ranges={d:[sum(r['missing_0_or_2_ranges'][d][i] for r in rows)/n for i in [0,1]] for d in ['lfs','or','lq']}
    scores['missing_0_or_2_ranges']=ranges
    scores['lss_missing_range']=[harmonic(*[ranges[d][i] for d in ['lfs','or','lq']]) for i in [0,1]]
    return scores

def main(root):
    cfg=verify(root)
    from .evaluator import parse_rating
    pairs=committed_pairs(root,cfg);per_item=[];per_pair={};anomalies=[]
    normal=0;retry=0;first_missing=0;last_missing=0
    for key,pair in pairs.items():
        rows=pair['items'];values={v:{d:[] for d in ['lfs','or','lq']} for v in ['official_first_pass','retry_completed']}
        for row in rows:
            q=read(root/f"data/questions_{row['source']}.json")[row['semantic_id']-1]
            assert row['question']==q['question'] and row['prompt_token_ids']==q['prompt_token_ids']
            assert row['vector_sha256']==sha(root/f'directions/{key}.pt') and row['config_sha256']==sha(root/'config.json')
            assert pair['hook']['per_request_real_rows'][row['request_id']]==len(row['prompt_token_ids'])+len(row['output_token_ids'])-1
            lidpath=root/f"lid/{row['key']}.json";lid=read(lidpath) if lidpath.exists() else None
            if lid:assert lid['generation_sha256']==objsha(row)
            record={**row,'lfs':lid['lfs'] if lid else None,'predicted_language':lid['predicted'] if lid else None,
                    'official_first_pass':{},'retry_completed':{}}
            for view in values:values[view]['lfs'].append(record['lfs'])
            for dim in ['or','lq']:
                path=root/f"judgments/{row['key']}/{dim}.json";j=read(path) if path.exists() else None
                if j:
                    assert j['source']==row['source'] and j['target']==row['target'] and j['generation_sha256']==objsha(row)
                    assert 1<=len(j['attempts'])<=2
                    for attempt in j['attempts']:assert parse_rating(attempt['raw'])==attempt['parsed']
                    if len(j['attempts'])==2:assert j['attempts'][0]['parsed'] is None;retry+=1
                    normal+=1;first=j['attempts'][0]['parsed'];last=next((a['parsed'] for a in j['attempts'] if a['parsed'] is not None),None)
                    assert last==j['value']
                else:first=last=None
                first_missing+=first is None;last_missing+=last is None
                for view,value in [('official_first_pass',first),('retry_completed',last)]:
                    record[view][dim]=value;values[view][dim].append(value)
            ids=row['output_token_ids'];grams=collections.Counter(tuple(ids[i:i+16]) for i in range(max(0,len(ids)-15)))
            repeat=max(grams.values(),default=0)
            record['max_repeated_16token_ngram']=repeat
            if not row['output'].strip() or row['length_limit_hit'] or repeat>=3:
                anomalies.append({'key':row['key'],'empty':not row['output'].strip(),'length_limit':row['length_limit_hit'],
                      'max_repeated_16token_ngram':repeat,'note':'Repetition heuristic for review; not a quality score'})
            per_item.append(record)
        result={'source':pair['source'],'target':pair['target'],'n':20,'generation_seconds':pair['stats']['generation_seconds'],
                'tokens':pair['stats']['tokens'],'empty':sum(not r['output'].strip() for r in rows),
                'length_limit':sum(r['length_limit_hit'] for r in rows)}
        for view,dimensions in values.items():
            scores={};denoms={};missing={};ranges={}
            for dim,vs in dimensions.items():
                valid=[v for v in vs if v is not None];scale=1 if dim=='lfs' else 2
                scores[dim]=sum(valid)/(scale*len(valid)) if valid else 0.0
                denoms[dim]=len(valid);missing[dim]=20-len(valid)
                ranges[dim]=[sum(valid)/(scale*20),(sum(valid)+scale*missing[dim])/(scale*20)]
            result[view]={**scores,'lss':harmonic(*scores.values()),'valid_denominators':denoms,'missing':missing,
                          'missing_0_or_2_ranges':ranges,'lss_missing_range':[harmonic(*[ranges[d][i] for d in scores]) for i in [0,1]]}
        per_pair[key]=result
    expected={f'{s}_to_{t}' for s,t in cfg['pairs']};absent=sorted(expected-set(pairs))
    views={}
    for view in ['official_first_pass','retry_completed']:
        rows=[p[view] for p in per_pair.values()]
        views[view]={'completed_scope_macro':aggregate(rows),
           'full_90_pair_macro':aggregate(rows) if not absent else None,
           'by_source':{l:aggregate([p[view] for p in per_pair.values() if p['source']==l]) for l in cfg['languages']},
           'by_target':{l:aggregate([p[view] for p in per_pair.values() if p['target']==l]) for l in cfg['languages']}}
    complete=not absent and normal==3600 and all(r['lfs'] is not None for r in per_item)
    summary={'complete':complete,'completed_pairs':len(pairs),'expected_pairs':90,'pair_coverage':len(pairs)/90,
          'answers':len(per_item),'expected_answers':1800,'missing_pairs':absent,'normal_judge_requests':normal,
          'expected_requests_for_completed_pairs':40*len(pairs),'retry_requests':retry,'first_missing_or_lq':first_missing,
          'final_missing_or_lq':last_missing,'views':views,'per_pair':per_pair,
          'empty':sum(not r['output'].strip() for r in per_item),'length_limits':sum(r['length_limit_hit'] for r in per_item),
          'repetition_flags':sum(a['max_repeated_16token_ngram']>=3 for a in anomalies),
          'warning':'Fixed configuration exploration on public validation first20; no method superiority or tuning claim'}
    write(root/'per_question.json',per_item);write(root/'anomalies.json',anomalies);write(root/'summary.json',summary)
    fields=['source','target','n','lfs','or','lq','lss','lfs_valid','or_valid','lq_valid','or_missing','lq_missing','empty','length_limit']
    for view in views:
        stream=io.StringIO();writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for p in per_pair.values():
            score=p[view];writer.writerow({**{k:p[k] for k in ['source','target','n','empty','length_limit']},
               **{d:score[d] for d in ['lfs','or','lq','lss']},**{d+'_valid':score['valid_denominators'][d] for d in ['lfs','or','lq']},
               **{d+'_missing':score['missing'][d] for d in ['or','lq']}})
        path=root/f'exports/{view}_pairs.csv';path.parent.mkdir(exist_ok=True);path.write_text(stream.getvalue(),encoding='utf8')
    write(root/'audit.json',{'passed':True,'pairs':len(pairs),'answers':len(per_item),'source_target_and_ids_checked':True,
         'raw_judge_reparsed':True,'all_frozen_hashes_verified':True,'normal_requests':normal,'retry_requests':retry})
    progress(root,'summary_complete',completed_pairs=len(pairs),answers=len(per_item),complete=complete)
