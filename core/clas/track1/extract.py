"""Run each experiment's complete statistics and direction modules on all experiment pairs."""
from .common import SEED, check, read, save_tensor, sha, verify_inputs, write


def run(root, _args, experiment):
    inputs = verify_inputs(root, experiment)
    import torch
    from transformers import AutoModelForCausalLM

    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = AutoModelForCausalLM.from_pretrained(
        inputs['model_path'], local_files_only=True, torch_dtype=torch.bfloat16,
        attn_implementation='sdpa', device_map='cuda:0')
    model.eval().requires_grad_(False)
    spec = experiment.model
    check(model.config.model_type == spec.model_type and model.config.hidden_size == spec.hidden_size,
          f'Unexpected model architecture: {spec.name}')

    # Conditions in the same run can share statistics only when both block and statistic match.
    stats_by_layer = {}
    files = {}
    for case in experiment.conditions:
        key = case.block, case.statistics
        if key not in stats_by_layer:
            stats = {}
            for lang in experiment.languages:
                stats[lang] = case.statistics(model, case.block, read(root / f'data/flores_{lang}.json'))
                save_tensor(root / f'statistics/{case.name}/{lang}.pt', stats[lang])
                print(f'{case.name} {lang}: {stats[lang]["token_count"]} tokens', flush=True)
            stats_by_layer[key] = stats
        stats = stats_by_layer[key]
        for source, target in experiment.pairs:
            name = f'vectors/{case.name}/{source}_to_{target}.pt'
            save_tensor(root / name, case.direction(stats[source], stats[target]))
            files[name] = sha(root / name)
    write(root / 'vectors.json', {'input_sha256': sha(root / 'inputs.json'), 'files': files})


def verify_vectors(root, experiment):
    manifest = read(root / 'vectors.json')
    check(manifest['input_sha256'] == sha(root / 'inputs.json'), 'Vectors belong to different inputs')
    expected = {f'vectors/{case.name}/{s}_to_{t}.pt' for case in experiment.conditions for s, t in experiment.pairs}
    check(set(manifest['files']) == expected, 'Expected vectors for every condition and every language pair')
    for name, digest in manifest['files'].items():
        check(sha(root / name) == digest, f'Direction checksum mismatch: {name}')
    return manifest
