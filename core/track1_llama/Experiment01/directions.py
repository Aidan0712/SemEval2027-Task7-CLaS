"""Full variance extraction and pooled-variance DiffMean for Llama Experiment01."""
from clas.track1.common import check


def language_statistics(model, block, token_rows):
    import torch

    size = model.config.hidden_size
    total32 = torch.zeros(size, device='cuda:0', dtype=torch.float32)
    total64 = torch.zeros_like(total32, dtype=torch.float64)
    squares = torch.zeros_like(total64)
    count = 0

    def accumulate(_module, _inputs, output):
        nonlocal count
        state = output[0] if isinstance(output, tuple) else output
        check(state.ndim == 3 and state.shape[0] == 1, 'Expected one unpadded sentence')
        x = state[0].double()
        total32.add_(state[0].float().sum(0))
        total64.add_(x.sum(0))
        squares.add_((x * x).sum(0))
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
    mean = total32.cpu() / count
    mean64, ex2 = total64.cpu() / count, squares.cpu() / count
    raw = ex2 - mean64.square()
    tol = 128 * torch.finfo(torch.float64).eps * torch.maximum(
        torch.maximum(ex2.abs(), mean64.square()), torch.ones_like(raw))
    check(torch.isfinite(raw).all() and (raw >= -tol).all(), 'Invalid population variance')
    check(torch.allclose(mean.double(), mean64, rtol=1e-5, atol=1e-5), 'Inconsistent FP32/FP64 means')
    return {'mean': mean, 'variance': raw.clamp_min(0), 'token_count': count}


def variance_weighted_direction(source, target):
    import torch

    delta = target['mean'] - source['mean']
    pooled = (source['variance'] + target['variance']) / 2
    positive = pooled[pooled > 0]
    check(positive.numel() > 0, 'No positive pooled variance')
    floor = torch.quantile(positive, 0.5)
    weighted = delta.double() / (pooled + floor)
    norm = weighted.norm(p=2)
    check(torch.isfinite(norm) and norm > 0, 'Invalid weighted mean difference')
    return {'unit_direction': (weighted / norm).float(), 'lambda': floor}
