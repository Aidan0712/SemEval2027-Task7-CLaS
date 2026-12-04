"""Collect FP32 sums and FP64 second moments; build both sets of 90 directions."""
from .common import (HIGH, LAYER, METHODS, PAIRS, SEED, check, read,
                     save_tensor, sha, verify_inputs, write)


def language_stats(model, token_rows):
    import torch

    size = model.config.hidden_size
    total32 = torch.zeros(size, device='cuda:0', dtype=torch.float32)
    total64 = torch.zeros_like(total32, dtype=torch.float64)
    squares = torch.zeros_like(total64)
    n = 0

    def accumulate(_module, _inputs, output):
        nonlocal n
        h = output[0] if isinstance(output, tuple) else output
        check(h.ndim == 3 and h.shape[0] == 1, 'Extraction expects one unpadded sentence')
        x = h[0].double()
        total32.add_(h[0].float().sum(0))
        total64.add_(x.sum(0))
        squares.add_((x * x).sum(0))
        n += h.shape[1]

    handle = model.model.layers[LAYER].register_forward_hook(accumulate)
    try:
        with torch.inference_mode():
            for row in token_rows:
                ids = torch.tensor([row], device='cuda:0')
                model.model(input_ids=ids, attention_mask=torch.ones_like(ids),
                            use_cache=False, return_dict=True)
    finally:
        handle.remove()
    check(n > 0 and n == sum(map(len, token_rows)), 'Extraction token count mismatch')
    mean = total32.cpu() / n
    mean64, ex2 = total64.cpu() / n, squares.cpu() / n
    raw = ex2 - mean64.square()
    tol = 128 * torch.finfo(torch.float64).eps * torch.maximum(
        torch.maximum(ex2.abs(), mean64.square()), torch.ones_like(raw))
    check(torch.isfinite(raw).all() and (raw >= -tol).all(), 'Invalid population variance')
    check(torch.allclose(mean.double(), mean64, rtol=1e-5, atol=1e-5), 'Inconsistent FP32/FP64 means')
    return {'mean': mean, 'variance': raw.clamp_min(0), 'token_count': n}


def directions(stats):
    import torch

    files = {}
    for source, target in PAIRS:
        s, t = stats[source], stats[target]
        pair = f'{source}_to_{target}'
        d = t['mean'] - s['mean']
        norm = d.norm(p=2)
        check(torch.isfinite(norm) and norm > 1e-6, f'Invalid mean difference: {pair}')
        files[METHODS[0], pair] = {'unit_direction': d / (norm + 1e-8)}
        pooled = (s['variance'] + t['variance']) / 2
        positive = pooled[pooled > 0]
        check(positive.numel() > 0, f'No positive pooled variance: {pair}')
        lam = torch.quantile(positive, 0.5)
        weighted = d.double() / (pooled + lam)
        norm = weighted.norm()
        check(torch.isfinite(norm) and norm > 0, f'Invalid weighted direction: {pair}')
        files[METHODS[1], pair] = {'unit_direction': (weighted / norm).float(), 'lambda': lam}
    return files


def run(root, _args):
    manifest = verify_inputs(root)
    if (root / 'vectors.json').exists():
        verify_vectors(root)
        return
    import torch
    from transformers import AutoModelForCausalLM

    stats = {}
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = AutoModelForCausalLM.from_pretrained(
        manifest['model_path'], local_files_only=True, torch_dtype=torch.bfloat16,
        attn_implementation='sdpa', device_map='cuda:0')
    model.eval().requires_grad_(False)
    check(model.config.model_type == 'llama' and model.config.hidden_size == 4096, 'Expected Llama 3.1 8B')
    for lang in HIGH:
        stats[lang] = language_stats(model, read(root / f'data/flores_{lang}.json'))
        save_tensor(root / f'statistics/{lang}.pt', stats[lang])
        print(f'{lang}: {stats[lang]["token_count"]} tokens', flush=True)
    files = {}
    for (method, pair), vector in directions(stats).items():
        name = f'vectors/{method}/{pair}.pt'
        save_tensor(root / name, vector)
        files[name] = sha(root / name)
    write(root / 'vectors.json', {'input_sha256': sha(root / 'inputs.json'), 'files': files})


def verify_vectors(root):
    manifest = read(root / 'vectors.json')
    check(manifest['input_sha256'] == sha(root / 'inputs.json'), 'Vectors belong to different inputs')
    expected = {f'vectors/{m}/{s}_to_{t}.pt' for m in METHODS for s, t in PAIRS}
    check(set(manifest['files']) == expected, 'Expected vectors for both methods and all 90 pairs')
    for name, digest in manifest['files'].items():
        check(sha(root / name) == digest, f'Direction checksum mismatch: {name}')
    return manifest
