import hashlib,json,os
from pathlib import Path
from datetime import datetime,timezone

EVALUATOR_SHA='7595cb1a57d9f21e4cadc6a36750fcd2eb6644b038cbd3bf14d56cc6b5b26d69'
def utc():return datetime.now(timezone.utc).isoformat()
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def write(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf8');os.replace(tmp,p)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def objsha(x):return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
def progress(root,stage,**kw):
    row={'utc':utc(),'stage':stage,**kw};write(root/'progress.json',row);print(json.dumps(row),flush=True)
def verify(root):
    manifest=read(root/'frozen_hashes.json')
    for name,digest in manifest.items():assert sha(root/name)==digest,('frozen file changed',name)
    return read(root/'config.json')
def harmonic(*xs):return 0.0 if min(xs)<=0 else len(xs)/sum(1/x for x in xs)
