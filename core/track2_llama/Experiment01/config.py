"""Compare ordinary DiffMean against the pooled-variance direction on Track 2."""
from dataclasses import replace

from clas.track1.common import Experiment
from track1_llama.Baseline0.config import BASELINE, MODEL
from track1_llama.Experiment01.config import WEIGHTED

from .directions import ordinary_direction

ORDINARY = replace(BASELINE, statistics=WEIGHTED.statistics, direction=ordinary_direction)
EXPERIMENT = Experiment('Track 2 Llama Experiment01', MODEL, (ORDINARY, WEIGHTED), track='t2')
