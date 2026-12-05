"""Tiny Baseline0: block 23 with the raw mean difference versus fixed alpha 5."""
from dataclasses import replace

from clas.track1.common import Experiment
from track1_tiny.Pilot01.config import FIXED, MODEL

from .directions import raw_norm_alpha, raw_norm_direction

RAW_NORM = replace(FIXED, name='block23_raw_norm', direction=raw_norm_direction, alpha=raw_norm_alpha)
EXPERIMENT = Experiment('Tiny Baseline0', MODEL, (FIXED, RAW_NORM))
