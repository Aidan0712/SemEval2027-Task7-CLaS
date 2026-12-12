"""Ordinary DiffMean normalization used in the Track 2 Llama control."""
from clas.track1.common import check


def ordinary_direction(source, target):
    import torch

    delta = target['mean'] - source['mean']
    norm = delta.norm(p=2)
    check(torch.isfinite(norm) and norm > 0, 'Invalid mean difference')
    return {'unit_direction': delta / norm, 'raw_norm': norm.item()}
