"""Shared protocol for both conditions."""
from pathlib import Path

from clas.languages import HIGH
from clas_style.common import read, sha, write

ASSETS = read(Path(__file__).with_name('assets.json'))
METHODS = ('ordinary_diffmean', 'variance_diffmean')
PAIRS = tuple((s, t) for s in HIGH for t in HIGH if s != t)
IDS = tuple(range(1, 21))
LAYER, ALPHA, SEED = 20, 5.0, 0
MAX_MODEL_LEN, MAX_TOKENS = 4096, 1024
JUDGE_CONTEXT, JUDGE_TOKENS = 8192, 512
ENGINE_ENV = {
    'VLLM_USE_V1': '1',
    'VLLM_ENABLE_V1_MULTIPROCESSING': '0',
    'VLLM_ALLOW_INSECURE_SERIALIZATION': '1',
}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def save_tensor(path, data):
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    torch.save(data, tmp)
    tmp.replace(path)


def resolve_model(name, revision, local_path):
    if local_path is not None:
        return str(local_path.resolve(strict=True))
    from huggingface_hub import snapshot_download

    return snapshot_download(name, revision=revision)


def verify_inputs(root):
    manifest = read(root / 'inputs.json')
    for name, digest in manifest['files'].items():
        check(sha(root / name) == digest, f'Prepared input changed: {name}')
    check(manifest['protocol'] == ASSETS, 'Prepared inputs use a different protocol')
    return manifest
