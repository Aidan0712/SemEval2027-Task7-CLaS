"""Same accumulator and direct model forward as the successful reference."""
import os,time
from .common import *

def main(root):
    cfg=verify(root)
    import torch,transformers
    from transformers import AutoModelForCausalLM
    assert transformers.__version__=='4.55.2' and torch.__version__==cfg['versions']['torch']
    torch.manual_seed(0);torch.backends.cuda.matmul.allow_tf32=False
    start=time.perf_counter();model=AutoModelForCausalLM.from_pretrained(cfg['model_path'],local_files_only=True,
              torch_dtype=torch.bfloat16,attn_implementation='sdpa',device_map='cuda:0')
    model.eval().requires_grad_(False);load_seconds=time.perf_counter()-start
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    assert model.config.hidden_size==4096 and model.config.num_hidden_layers==32
    assert model.config._attn_implementation=='sdpa'
    # JSON snapshots stringify integer id2label keys. Compare in the same
    # representation without ignoring any configuration field.
    actual=json.loads(json.dumps(model.config.to_dict()))
    reference=read(root/'reference_resolved.json')['model_config']
    differences={k:{'actual':actual.get(k),'reference':reference.get(k)}
                 for k in set(actual)|set(reference) if actual.get(k)!=reference.get(k)}
    write(root/'config_comparison.json',{'normalization':'JSON round trip; no fields excluded',
          'equal':not differences,'differences':differences})
    assert not differences,'Resolved model changed; see config_comparison.json'
    write(root/'resolved.json',{'model_config':model.config.to_dict(),'model_load_count':1,'load_seconds':load_seconds,
          'attention':model.config._attn_implementation,'eval':not model.training,'frozen_weights':True,'device':str(model.device)})
    summaries={}
    for lang in cfg['languages']:
        if lang in cfg['reuse']:
            t=time.perf_counter();cached=root/cfg['reuse'][lang]['cached_file'];assert sha(cached)==cfg['reuse'][lang]['sha256']
            import shutil
            out=root/f'statistics/{lang}.pt';out.parent.mkdir(exist_ok=True);shutil.copy(cached,out)
            summaries[lang]={'mode':'reused','current_extract_seconds':0.0,'copy_seconds':time.perf_counter()-t,
                  'original_run_statistics':cfg['reuse'][lang]['original_statistics'],'source':cfg['reuse'][lang],
                  'counts':cfg['counts'][lang],'sha256':sha(out),'current_gpu_peak':None}
            write(root/f'statistics/{lang}.json',summaries[lang]);progress(root,'reuse_complete',language=lang);continue
        rows=read(root/f'data/flores_{lang}.json');count=0;calls=0
        total=torch.zeros(model.config.hidden_size,device='cuda',dtype=torch.float32)
        def hook(module,inputs,out):
            nonlocal count,calls
            h=out[0] if isinstance(out,tuple) else out
            assert h.ndim==3 and h.shape[0]==1
            total.add_(h[0].float().sum(dim=0));count+=h.shape[1];calls+=1
        block=model.model.layers[cfg['layer']];initial=len(block._forward_hooks)
        handle=block.register_forward_hook(hook)
        torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter()
        try:
            with torch.inference_mode():
                for i,row in enumerate(rows):
                    ids=torch.tensor([row['input_ids']],device='cuda')
                    model.model(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False,return_dict=True)
                    if (i+1)%400==0:progress(root,'extraction',language=lang,sentences=i+1,total=len(rows))
        finally:handle.remove()
        torch.cuda.synchronize();seconds=time.perf_counter()-start
        assert len(block._forward_hooks)==initial and calls==1012
        assert count==cfg['counts'][lang]['used_all_tokens']
        sums=total.cpu();mean=sums/count
        assert torch.isfinite(mean).all()
        out=root/f'statistics/{lang}.pt';out.parent.mkdir(exist_ok=True);tmp=out.with_suffix('.tmp')
        torch.save({'sum':sums,'mean':mean,'token_count':count},tmp);os.replace(tmp,out)
        summaries[lang]={'mode':'new','current_extract_seconds':seconds,'sentences':calls,'tokens':count,
                         'tokens_per_second':count/seconds,'peak_allocated':torch.cuda.max_memory_allocated(),
                         'peak_reserved':torch.cuda.max_memory_reserved(),'counts':cfg['counts'][lang],
                         'sha256':sha(out),'data_sha256':sha(root/f'data/flores_{lang}.json'),'hook_removed':True}
        write(root/f'statistics/{lang}.json',summaries[lang]);progress(root,'language_complete',language=lang,seconds=seconds)
    write(root/'extraction_complete.json',{'languages':10,'new':sum(x['mode']=='new' for x in summaries.values()),
         'reused':sum(x['mode']=='reused' for x in summaries.values()),'model_load_count':1,'load_seconds':load_seconds,
         'new_extraction_seconds':sum(x['current_extract_seconds'] for x in summaries.values()),'statistics':summaries,'utc':utc()})
