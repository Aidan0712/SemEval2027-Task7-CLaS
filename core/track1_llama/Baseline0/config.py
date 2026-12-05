"""Llama Baseline0: ordinary DiffMean at block 20 with fixed strength 5."""
from pathlib import Path

from clas.track1.common import Condition, Experiment, Model

from .directions import language_mean, mean_difference

MODEL = Model.from_assets(Path(__file__).with_name('assets.json'), model_type='llama',
                          hidden_size=4096, bos=128000, stop_ids=(128001, 128008, 128009),
                          adapter='track1_llama.Baseline0.adapter',
                          evidence_key='next_layer_merged_residual_exact', score_protocol='llama')


def fixed_alpha_5(_vector):
    return 5.0


BASELINE = Condition('ordinary_diffmean', 20, language_mean, mean_difference, fixed_alpha_5)
EXPERIMENT = Experiment('Llama Baseline0', MODEL, (BASELINE,))
