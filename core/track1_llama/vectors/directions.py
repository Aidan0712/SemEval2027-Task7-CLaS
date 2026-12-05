"""Build all directed T1 pairs on CPU, then validate saved tensor values."""
import os,time
from .common import *

def main(root):
    cfg=verify(root)
    import torch
    start=time.perf_counter();means={}
    for lang in cfg['languages']:
        p=root/f'statistics/{lang}.pt';meta=read(root/f'statistics/{lang}.json');assert sha(p)==meta['sha256']
        data=torch.load(p,map_location='cpu',weights_only=True)
        assert data['token_count']==cfg['counts'][lang]['used_all_tokens']
        assert torch.equal(data['sum']/data['token_count'],data['mean'])
        assert data['mean'].shape==(cfg['hidden_size'],) and data['mean'].dtype==torch.float32
        means[lang]=data['mean']
    entries={}
    for source,target in cfg['pairs']:
        d=means[target]-means[source];norm=d.norm(p=2);v=d/(norm+1e-8)
        assert norm>1e-6 and torch.isfinite(d).all() and torch.isfinite(v).all()
        key=f'{source}_to_{target}';path=root/f'directions/{key}.pt';path.parent.mkdir(exist_ok=True)
        tmp=path.with_suffix('.tmp');torch.save({'direction':d,'unit_direction':v,'raw_norm':norm},tmp);os.replace(tmp,path)
        entries[key]={'source':source,'target':target,'path':str(path.relative_to(root)),'sha256':sha(path),'raw_norm':norm.item(),
                      'unit_norm':v.norm().item(),'source_mean_sha256':sha(root/f'statistics/{source}.pt'),
                      'target_mean_sha256':sha(root/f'statistics/{target}.pt'),'alpha_applied':False}
    write(root/'directions.json',{'count':90,'layer':20,'future_default_alpha':5,'alpha_applied':False,
          'dtype':'float32','shape':[4096],'formula':'target-source; v=d/(L2(d)+1e-8)','entries':entries})
    write(root/'direction_timing.json',{'cpu_seconds':time.perf_counter()-start,'utc':utc()})
