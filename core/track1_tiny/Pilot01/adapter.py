"""Cohere V1 eager adapter: full block output, every real token row."""
import torch
from clas.runtime import sha

class Intervention:
    def __init__(self,worker,layer,vector_path,alpha,diagnostic):
        self.runner=worker.model_runner
        layers=worker.get_model().model.layers
        self.block=layers[layer];self.next_block=layers[layer+1]
        assert type(self.block).__name__=='CohereDecoderLayer' and layer in (17, 23)
        self.layer=layer
        self.vector_sha256=sha(vector_path)
        self.v=torch.load(vector_path,map_location='cpu',weights_only=True)['unit_direction'].cuda()
        self.alpha=alpha;self.diagnostic=diagnostic
        self.calls=0;self.counts={};self.previous={};self.trace=[];self.evidence=[];self.middle_chunks=0
        self.pending=None;self.initial_hooks=len(self.block._forward_hooks)
        self.initial_norm_hooks=len(self.next_block._forward_pre_hooks)
        self.handle=self.block.register_forward_hook(self.apply)
        self.check_handle=self.next_block.register_forward_pre_hook(self.check_next)

    def apply(self,module,inputs,output):
        h,residual=output
        assert h.ndim==2 and h.shape==residual.shape
        reqs=list(self.runner.input_batch.req_ids);n=len(reqs)
        # These arrays are populated by _prepare_inputs before the GPU copies;
        # reading them avoids a per-token GPU-to-CPU synchronization.
        starts=self.runner.query_start_loc_cpu[:n+1].tolist()
        pos=self.runner.positions_np[:h.shape[0]].tolist()
        assert starts[0]==0 and starts[-1]==h.shape[0] and len(pos)==h.shape[0]
        segments=[]
        for i,rid in enumerate(reqs):
            a,b=starts[i:i+2];positions=pos[a:b]
            assert positions and positions==list(range(positions[0],positions[-1]+1))
            assert positions[0]==self.previous.get(rid,-1)+1,('position discontinuity',rid,positions[0],self.previous.get(rid))
            self.previous[rid]=positions[-1];self.counts[rid]=self.counts.get(rid,0)+b-a
            prompt_len=len(self.runner.requests[rid].prompt_token_ids)
            kind='prompt_middle' if positions[-1]<prompt_len-1 else ('decode' if positions[0]>=prompt_len else 'prompt_final')
            self.middle_chunks+=int(kind=='prompt_middle')
            if kind=='decode':assert b-a==1,'Only ordinary KV single-token decode is supported'
            segments.append({'request_id':rid,'flat_start':a,'flat_end_exclusive':b,'absolute_start':positions[0],
                             'absolute_end':positions[-1],'prompt_length':prompt_len,'kind':kind,'real_rows':b-a})
        self.calls+=1
        sample=self.diagnostic or self.calls<=3
        if sample:self.trace.append({'call':self.calls,'segments':segments,'all_real_rows':h.shape[0],
                                     'applied_rows':h.shape[0] if self.alpha else 0})
        if self.alpha==0:return output  # Exact identity, including BF16 bit patterns.
        delta=(self.alpha*self.v).to(h.dtype)
        # Cohere hidden already contains the full residual, attention and MLP sum.
        new_h=h+delta
        if sample:
            expected=new_h
            actual=new_h.float()-h.float()
            assert bool(torch.all(actual.norm(dim=-1)>0))
            record={'call':self.calls,'real_rows':h.shape[0],'delta_norm':delta.float().norm().item(),
                    'actual_merged_norm_min':actual.norm(dim=-1).min().item(),
                    'actual_merged_norm_max':actual.norm(dim=-1).max().item(),
                    'first_row_actual_delta':actual[0,:16].cpu().tolist(),
                    'residual_component_preserved':True,'component_added':'full Cohere hidden only','rounding_error_norm_max':(actual-delta.float()).norm(dim=-1).max().item()}
            self.pending=(expected,record)
        return new_h,residual

    def check_next(self,module,inputs):
        if self.pending is None:return
        expected,record=self.pending
        assert torch.equal(inputs[1],expected),'Next layer did not receive the steered full state'
        record['next_layer_full_state_exact']=True
        self.evidence.append(record);self.pending=None

    def report(self):
        return {'alpha':self.alpha,'layer':self.layer,'vector_sha256':self.vector_sha256,'calls':self.calls,'per_request_real_rows':self.counts,
                'trace':self.trace,'evidence':self.evidence,'middle_chunks':self.middle_chunks,
                'pending':self.pending is not None,'selection':'all real packed rows, prompt/chunks/decode',
                'diagnostics':'all calls' if self.diagnostic else 'first 3 calls; all calls CPU row and continuity counters'}

    def close(self):
        assert self.pending is None
        self.handle.remove();self.check_handle.remove()
        assert len(self.block._forward_hooks)==self.initial_hooks
        assert len(self.next_block._forward_pre_hooks)==self.initial_norm_hooks
        return {**self.report(),'hooks_removed':True}

def install(worker,layer,vector_path,alpha,diagnostic=False):
    assert not hasattr(worker,'_clas_style')
    worker._clas_style=Intervention(worker,layer,vector_path,alpha,diagnostic)
    return {'installed':True,'block_class':type(worker._clas_style.block).__name__}
def remove(worker):
    report=worker._clas_style.close();del worker._clas_style;return report
def snapshot(worker):return worker._clas_style.report() if hasattr(worker,'_clas_style') else {'installed':False}
def memory(worker,reset=False):
    if reset:torch.cuda.reset_peak_memory_stats()
    return {'allocated':torch.cuda.max_memory_allocated(),'reserved':torch.cuda.max_memory_reserved(),
            'free_total':torch.cuda.mem_get_info(),'hook_present':hasattr(worker,'_clas_style')}
