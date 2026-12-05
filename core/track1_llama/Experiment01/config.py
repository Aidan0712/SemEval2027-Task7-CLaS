"""Compare ordinary DiffMean to the new pooled-variance direction at the same strength."""
from clas.track1.common import Condition, Experiment
from track1_llama.Baseline0.config import BASELINE, MODEL, fixed_alpha_5

from .directions import language_statistics, variance_weighted_direction

WEIGHTED = Condition('variance_diffmean', BASELINE.block, language_statistics,
                     variance_weighted_direction, fixed_alpha_5)
EXPERIMENT = Experiment('Llama Experiment01', MODEL, (BASELINE, WEIGHTED))
