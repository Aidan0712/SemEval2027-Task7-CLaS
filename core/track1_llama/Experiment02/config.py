"""Experiment02 extends the Experiment01 comparison to every Track 1 direction."""
from clas.track1.common import Experiment
from track1_llama.Baseline0.config import BASELINE, MODEL
from track1_llama.Experiment01.config import WEIGHTED

EXPERIMENT = Experiment('Llama Experiment02', MODEL, (BASELINE, WEIGHTED))
