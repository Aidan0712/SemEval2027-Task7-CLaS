"""Token-weighted FP32 means and ordinary DiffMean for Llama Baseline0."""
from clas.track1.common import check


def language_mean(model, block, token_rows):
    import torch

    total = torch.zeros(model.config.hidden_size, device='cuda:0', dtype=torch.float32)
    count = 0

    def accumulate(_module, _inputs, output):
        nonlocal count
        state = output[0] if isinstance(output, tuple) else output
        check(state.ndim == 3 and state.shape[0] == 1, 'Expected one unpadded sentence')
        total.add_(state[0].float().sum(0))
        count += state.shape[1]

    hook = model.model.layers[block].register_forward_hook(accumulate)
    try:
        with torch.inference_mode():
            for row in token_rows:
                ids = torch.tensor([row], device='cuda:0')
                model.model(input_ids=ids, attention_mask=torch.ones_like(ids),
                            use_cache=False, return_dict=True)
    finally:
        hook.remove()
    check(count > 0 and count == sum(map(len, token_rows)), 'Extraction token count mismatch')
    mean = total.cpu() / count
    check(torch.isfinite(mean).all(), 'Non-finite activation mean')
    return {'mean': mean, 'token_count': count}


def mean_difference(source, target):
    import torch

    delta = target['mean'] - source['mean']
    norm = delta.norm(p=2)
    check(torch.isfinite(norm) and norm > 1e-6, 'Invalid mean difference')
    return {'unit_direction': delta / (norm + 1e-8), 'raw_norm': norm.item()}
