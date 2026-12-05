"""Tiny Pilot01: move ordinary DiffMean to the Cohere model at block 23."""
from pathlib import Path

from clas.track1.common import Condition, Experiment, Model
from track1_llama.Baseline0.config import fixed_alpha_5
from track1_llama.Baseline0.directions import language_mean, mean_difference

MODEL = Model.from_assets(Path(__file__).with_name('assets.json'), model_type='cohere2',
                          hidden_size=2048, bos=2, stop_ids=(3, 6),
                          adapter='track1_tiny.Pilot01.adapter',
                          evidence_key='next_layer_full_state_exact', score_protocol='tiny')
FIXED = Condition('block23_a5', 23, language_mean, mean_difference, fixed_alpha_5)
EXPERIMENT = Experiment('Tiny Pilot01', MODEL, (FIXED,))
