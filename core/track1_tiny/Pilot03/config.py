"""Tiny Pilot03: compare the raw-norm scheme against fixed alpha 10 at block 23."""
from clas.track1.common import Experiment
from track1_tiny.Baseline0.config import RAW_NORM
from track1_tiny.Pilot01.config import MODEL
from track1_tiny.Pilot02.config import ALPHA10

EXPERIMENT = Experiment('Tiny Pilot03', MODEL, (ALPHA10, RAW_NORM))
