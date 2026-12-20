"""Track 3 Tiny baseline: raw-norm DiffMean for de, ja and ru."""
from dataclasses import replace

from track2_tiny.Baseline0.config import EXPERIMENT as TRACK2

EXPERIMENT = replace(TRACK2, name='Track 3 Tiny Baseline0', track='t3')
