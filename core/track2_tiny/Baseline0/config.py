"""Track 2 Tiny baseline: block 23 with the raw norm applied once."""
from dataclasses import replace

from clas.track1.common import Experiment
from track1_tiny.Baseline0.config import RAW_NORM
from track1_tiny.Pilot01.config import MODEL

EXPERIMENT = Experiment('Track 2 Tiny Baseline0', replace(MODEL, score_protocol='track2'),
                        (RAW_NORM,), track='t2')
