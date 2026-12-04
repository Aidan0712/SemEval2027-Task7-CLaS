"""Add a versioned saved-text parsing correction; no model calls or overwrites."""
import hashlib,json,re,time,sys
from pathlib import Path

VERSION='explicit_unique_bracket_comma_v2'
def read(p):return json.loads(p.read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):
    assert not p.exists(),str(p)
    p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf8')
def parse(text):
    labels=list(re.finditer(r'(?im)^\s*Rating\s*:',text))
    hit=re.search(r'(?im)^\s*Rating\s*:\s*\[\[([012])\]\][ \t]*,[ \t]+(?=[A-Za-z])',text)
    if len(labels)!=1 or not hit:return None
    value=int(hit[1]);others=re.findall(r'\[\[([012])\]\]',text)
    if any(int(x)!=value for x in others):return None
    if re.search(r'(?i)\b(?:or|alternatively)\s+(?:\[\[)?[012]',text[hit.end():]):return None
    return {'value':value,'parser_version':VERSION,'span':[hit.start(),hit.end()],
            'evidence':hit.group(0).strip(),'reason':'single explicit bracketed Rating followed by comma and explanation'}
def main(root):
    timer=time.perf_counter();index=read(root/'merged/index.json');corrections=[]
    for row in index:
        for dim,score in row['scores']['supplemental_restored'].items():
            if score['value'] is not None or score['protocol']!='supplemental_format_first_128_v1':continue
            prior=root/score['path'];old=read(prior);evidence=parse(old['raw'])
            if evidence is None:continue
            p=root/f"supplemental_v2/{row['key']}/{dim}.json"
            record={'key':row['key'],'dimension':dim,'value':evidence['value'],'evidence':evidence,
                    'protocol':'supplemental_saved_judge_parse_v2','judge_requests':0,'origin':row['generation_origin'],
                    'prior_supplemental_path':score['path'],'prior_supplemental_sha256':sha(prior),
                    'generation_sha256':row['generation_record_sha256'],'raw':old['raw']}
            write(p,record);corrections.append({'key':row['key'],'dimension':dim,'value':evidence['value']})
            row['scores']['supplemental_restored'][dim]={'value':evidence['value'],'protocol':record['protocol'],
                'path':p.relative_to(root).as_posix(),'sha256':sha(p),'origin':row['generation_origin']}
    expected={'ja_to_en_008','ko_to_ja_008'};assert {r['key'] for r in corrections}==expected
    summary=read(root/'summary.json');view=read(root/'merged/supplemental_restored.json')
    for pair,p in view['per_pair'].items():
        rows=[r for r in index if r['pair']==pair]
        for dim in ['lfs','or','lq']:
            vals=[r['scores']['supplemental_restored'][dim]['value'] for r in rows];valid=[v for v in vals if v is not None];scale=1 if dim=='lfs' else 2
            p[dim]=sum(valid)/(scale*len(valid)) if valid else 0
            p['valid_denominators'][dim]=len(valid);p['missing'][dim]=len(rows)-len(valid)
            p['missing_0_or_2_ranges'][dim]=[sum(valid)/(scale*20),(sum(valid)+(20-len(valid))*scale)/(scale*20)]
        vs=[p[d] for d in ['lfs','or','lq']];p['lss']=0 if min(vs)<=0 else 3/sum(1/v for v in vs)
    macro={d:sum(p[d] for p in view['per_pair'].values())/len(view['per_pair']) for d in ['lfs','or','lq']}
    macro['lss']=0 if min(macro.values())<=0 else 3/sum(1/v for v in macro.values())
    view.update({'completed_scope_macro':macro,'full_90_pair_macro':macro if summary['coverage_complete'] else None,
                 'valid_denominators':{d:sum(p['valid_denominators'][d] for p in view['per_pair'].values()) for d in ['lfs','or','lq']},
                 'missing':{d:sum(p['missing'][d] for p in view['per_pair'].values()) for d in ['lfs','or','lq']},'parser_correction_version':VERSION})
    summary['views']['supplemental_restored']={k:v for k,v in view.items() if k!='per_pair'}
    for old in summary['old_missing_resolution']:
        match=next((r for r in corrections if r['key']==old['key']),None)
        if match:old.update({'value':match['value'],'postparse_protocol':'supplemental_saved_judge_parse_v2'})
    summary['parser_corrections']=corrections;summary['prior_summary_sha256']=sha(root/'summary.json')
    summary['no_additional_model_requests']=True
    write(root/'merged_v2/index.json',index);write(root/'merged_v2/supplemental_restored.json',view);write(root/'summary_v2.json',summary)
    runtime=read(root/'runtime.json');state=read(root/'state.json')
    write(root/'delivery_status.json',{'status':'completed' if summary['coverage_complete'] and not any(view['missing'].values()) else 'partial',
        'initial_supervisor_status':state['status'],'initial_pipeline_seconds':state['seconds'],
        'through_parser_correction_seconds':time.time()-runtime['start_epoch'],'postparse_cpu_seconds':time.perf_counter()-timer,
        'judge_requests_added':0,'shutdown':False,'wechat':False,'parser_version':VERSION})
    print(json.dumps({'corrections':corrections,'missing':view['missing']}))

if __name__=='__main__':main(Path(sys.argv[1]))
