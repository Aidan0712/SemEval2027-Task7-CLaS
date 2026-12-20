"""Track 3 Llama baseline: pooled-variance DiffMean for de, ja and ru."""
from dataclasses import replace

from track2_llama.Baseline0.config import EXPERIMENT as TRACK2

EXPERIMENT = replace(TRACK2, name='Track 3 Llama Baseline0', track='t3')
