import os,time
from track1_llama.baseline.common import *
def main(root):
    cfg=verify(root)
    import torch,transformers
    from transformers import AutoModelForCausalLM
    torch.manual_seed(0);torch.backends.cuda.matmul.allow_tf32=False
    start=time.perf_counter();model=AutoModelForCausalLM.from_pretrained(cfg['model_path'],local_files_only=True,
        torch_dtype=torch.bfloat16,attn_implementation='sdpa',device_map='cuda:0')
    model.eval().requires_grad_(False);load=time.perf_counter()-start
    assert json.loads(json.dumps(model.config.to_dict()))==read(root/'reference/extraction_resolved.json')['model_config']
    write(root/'extraction/resolved.json',{'load_seconds':load,'model_load_count':1,'model_config':model.config.to_dict(),
        'eval':not model.training,'frozen':not any(p.requires_grad for p in model.parameters()),'versions':{'torch':torch.__version__,'transformers':transformers.__version__}})
    results={};variances={};means={}
    for lang in cfg['languages']:
        rows=read(root/f'data/flores_{lang}.json');n=0;calls=0
        total=torch.zeros(4096,device='cuda',dtype=torch.float64);square=torch.zeros_like(total)
        old_sum=torch.zeros(4096,device='cuda',dtype=torch.float32)
        def hook(module,inputs,out):
            nonlocal n,calls
            h=out[0] if isinstance(out,tuple) else out
            assert h.ndim==3 and h.shape[0]==1
            x=h[0].double();total.add_(x.sum(0));square.add_((x*x).sum(0))
            old_sum.add_(h[0].float().sum(0));n+=h.shape[1];calls+=1
        block=model.model.layers[20];initial=len(block._forward_hooks);handle=block.register_forward_hook(hook)
        torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter()
        try:
            with torch.inference_mode():
                for i,row in enumerate(rows):
                    ids=torch.tensor([row['input_ids']],device='cuda')
                    model.model(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False,return_dict=True)
                    if (i+1)%400==0:progress(root,'variance_extraction',language=lang,sentences=i+1)
        finally:handle.remove()
        torch.cuda.synchronize();elapsed=time.perf_counter()-start
        assert calls==1012 and n==cfg['counts'][lang]['used_all_tokens'] and len(block._forward_hooks)==initial
        sm=total.cpu();sq=square.cpu();mean=sm/n;raw=sq/n-mean.square()
        tol=128*torch.finfo(torch.float64).eps*torch.maximum(torch.maximum((sq/n).abs(),mean.square()),torch.ones_like(mean))
        assert torch.isfinite(raw).all() and (raw>=-tol).all(),f'Invalid negative variance for {lang}'
        var=raw.clamp_min(0);old=torch.load(root/f'reference/means/{lang}.pt',weights_only=True,map_location='cpu')
        fp32mean=old_sum.cpu()/n
        assert n==old['token_count'] and torch.allclose(fp32mean,old['mean'],**cfg['mean_check'])
        assert torch.allclose(mean,old['mean'].double(),**cfg['mean_check'])
        means[lang]=old['mean'];variances[lang]=var
        path=root/f'variance/{lang}.pt';path.parent.mkdir(exist_ok=True);tmp=path.with_suffix('.tmp')
        torch.save({'sum':sm,'sum_squares':sq,'token_count':n,'mean':mean,'variance':var,
                    'old_definition_sum_fp32':old_sum.cpu(),'mean_for_direction':old['mean']},tmp);os.replace(tmp,path)
        results[lang]={'sentences':calls,'tokens':n,'counts':cfg['counts'][lang],'seconds':elapsed,'sha256':sha(path),
            'data_sha256':sha(root/f'data/flores_{lang}.json'),'old_mean_sha256':sha(root/f'reference/means/{lang}.pt'),
            'fp32_mean_exact':torch.equal(fp32mean,old['mean']),'fp32_mean_max_abs_error':(fp32mean-old['mean']).abs().max().item(),
            'fp64_mean_max_abs_error':(mean-old['mean'].double()).abs().max().item(),'negative_components_clamped':int((raw<0).sum()),
            'minimum_raw_variance':raw.min().item(),'peak_allocated':torch.cuda.max_memory_allocated(),'hook_removed':True}
        write(root/f'variance/{lang}.json',results[lang]);progress(root,'variance_language_complete',language=lang,seconds=elapsed)
    entries={}
    for s,t in cfg['pairs']:
        d=means[t]-means[s];pooled=(variances[s]+variances[t])/2;positive=pooled[pooled>0]
        assert positive.numel()>0
        # Statistical median: midpoint of middle two for an even number of dimensions.
        lam=torch.quantile(positive,.5);assert torch.isfinite(lam) and lam>0
        dv=d.double()/(pooled+lam);norm=dv.norm();assert torch.isfinite(norm) and norm>0
        unit=(dv/norm).float();assert torch.isfinite(unit).all() and abs(unit.norm().item()-1)<1e-6
        key=f'{s}_to_{t}';p=root/f'directions/{key}.pt';p.parent.mkdir(exist_ok=True)
        torch.save({'direction':d,'pooled_variance':pooled,'lambda':lam,'variance_direction':dv,'unit_direction':unit},p)
        original=torch.load(root/f'reference/directions/{key}.pt',weights_only=True,map_location='cpu')
        assert torch.equal(d,original['direction'])
        entries[key]={'lambda':lam.item(),'positive_components':positive.numel(),'unit_norm':unit.norm().item(),
            'cosine_with_original':torch.nn.functional.cosine_similarity(unit,original['unit_direction'],dim=0).item(),
            'sha256':sha(p),'alpha_applied':False,'lambda_median':'linear midpoint median (torch.quantile q=0.5)'}
    write(root/'directions.json',{'entries':entries,'count':5,'alpha_applied':False})
    write(root/'extraction/complete.json',{'languages':results,'load_seconds':load,'model_load_count':1,'directions':entries})
    write(root/'derived_hashes.json',{p.relative_to(root).as_posix():sha(p) for folder in ['directions','variance'] for p in (root/folder).glob('*')})
