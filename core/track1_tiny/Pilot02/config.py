"""Tiny Pilot02: test a different extraction/injection block and a larger fixed strength."""
from dataclasses import replace

from clas.track1.common import Experiment
from track1_tiny.Pilot01.config import FIXED, MODEL


def fixed_alpha_10(_vector):
    return 10.0


BLOCK17 = replace(FIXED, name='block17_a5', block=17)
ALPHA10 = replace(FIXED, name='block23_a10', alpha=fixed_alpha_10)
EXPERIMENT = Experiment('Tiny Pilot02', MODEL, (FIXED, BLOCK17, ALPHA10))
