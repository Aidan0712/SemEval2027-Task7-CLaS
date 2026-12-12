"""Track 2 Llama baseline: full-position pooled-variance DiffMean."""
from clas.track1.common import Experiment
from track1_llama.Baseline0.config import MODEL
from track1_llama.Experiment01.config import WEIGHTED

EXPERIMENT = Experiment('Track 2 Llama Baseline0', MODEL, (WEIGHTED,), track='t2')
