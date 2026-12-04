from clas_style.common import *
import time

def write(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp')
    with tmp.open('w',encoding='utf8') as out:
        out.write(json.dumps(value,ensure_ascii=False,indent=2));out.flush();os.fsync(out.fileno())
    os.replace(tmp,p)

def remaining(root, generation=False):
    runtime=read(root/'runtime.json')
    cutoff=runtime['generation_deadline_epoch' if generation else 'deadline_epoch']
    return cutoff-time.time()

def pair_fingerprint(root,cfg,key):
    source,target=key.split('_to_')
    return objsha({'config':sha(root/'config.json'),'pair':key,
                   'questions':sha(root/f'data/questions_{source}.json'),
                   'vector':sha(root/f'directions/{key}.pt')})

def next_pair_estimate(seconds,cfg):
    return max(seconds[-10:] or [cfg['initial_pair_estimate_seconds']])*cfg['estimate_safety_multiplier']+5

def committed_pairs(root,cfg,acceptance=False):
    result={}
    work=root/'acceptance' if acceptance else root
    pairs=cfg['acceptance']['pairs'] if acceptance else cfg['pairs']
    count=2 if acceptance else 20
    for source,target in pairs:
        key=f'{source}_to_{target}';path=work/f'pairs/{key}.json'
        if not path.exists():continue
        record=read(path)
        assert record['fingerprint']==pair_fingerprint(root,cfg,key),key
        assert record['source']==source and record['target']==target
        assert len(record['items'])==count and [r['semantic_id'] for r in record['items']]==list(range(1,count+1))
        assert record.get('scope','formal')==('acceptance' if acceptance else 'formal')
        assert record['hook']['hooks_removed'] and not record['hook']['pending']
        result[key]=record
    return result
