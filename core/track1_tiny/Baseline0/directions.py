"""Build the complete raw-norm DiffMean vector and strength for Tiny Baseline0."""
from clas.track1.common import check


def raw_norm_direction(source, target):
    import torch

    delta = target['mean'] - source['mean']
    norm = delta.norm(p=2)
    check(torch.isfinite(norm) and norm > 1e-6, 'Invalid mean difference')
    # The generation hook consumes a unit vector and a separate coefficient.
    return {'unit_direction': delta / (norm + 1e-8), 'raw_norm': norm.item()}


def raw_norm_alpha(vector):
    from math import isfinite

    alpha = float(vector['raw_norm'])
    check(isfinite(alpha) and alpha > 0, 'Invalid raw-norm strength')
    return alpha
