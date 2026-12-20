"""Frozen data and runtime settings for the shared experiment pipeline."""
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

from clas.languages import T3_TARGETS, pairs
from clas.runtime import read, sha, write

ASSETS = read(Path(__file__).with_name('assets.json'))
IDS = tuple(range(1, 21))
SEED = 0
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


@dataclass(frozen=True)
class Model:
    name: str
    revision: str
    template_hash: str
    model_type: str
    hidden_size: int
    bos: int
    stop_ids: tuple[int, ...]
    adapter: str
    evidence_key: str
    score_protocol: str

    @classmethod
    def from_assets(cls, path, **kwargs):
        assets = read(path)
        return cls(assets['model'], assets['model_revision'], assets['chat_template_sha256'], **kwargs)


@dataclass(frozen=True)
class Condition:
    name: str
    block: int
    statistics: Callable
    direction: Callable
    alpha: Callable

    def protocol(self):
        def ref(function):
            return f'{function.__module__}:{function.__name__}'

        return {'name': self.name, 'block': self.block, 'statistics': ref(self.statistics),
                'direction': ref(self.direction), 'alpha': ref(self.alpha)}


@dataclass(frozen=True)
class Experiment:
    name: str
    model: Model
    conditions: tuple[Condition, ...]
    track: str = 't1'
    generation_batch_size: int = 20

    @property
    def pairs(self):
        if self.track == 't3':
            return tuple(pair for target in sorted(T3_TARGETS) for pair in pairs(self.track, target))
        return tuple(pairs(self.track))

    @property
    def languages(self):
        return tuple(dict.fromkeys(lang for pair in self.pairs for lang in pair))

    @property
    def question_ids(self):
        return tuple(range(1, 71)) if self.track == 't3' else IDS

    @property
    def question_hashes(self):
        if self.track == 't3':
            return read(Path(__file__).with_name('track3_questions.json'))
        return ASSETS['question_hashes']

    def protocol(self):
        model = asdict(self.model)
        model['stop_ids'] = list(model['stop_ids'])
        protocol = {'experiment': self.name, 'model': model, 'assets': ASSETS,
                    'conditions': [case.protocol() for case in self.conditions]}
        if self.track != 't1':
            protocol.update(track=self.track, pairs=[list(pair) for pair in self.pairs])
        if self.track == 't3':
            protocol.update(question_ids=list(self.question_ids), question_hashes=self.question_hashes,
                            generation_batch_size=self.generation_batch_size)
        return protocol


def verify_inputs(root, experiment):
    manifest = read(root / 'inputs.json')
    check(manifest['protocol'] == experiment.protocol(), 'Run directory belongs to a different experiment')
    for name, digest in manifest['files'].items():
        check(sha(root / name) == digest, f'Prepared input changed: {name}')
    return manifest
