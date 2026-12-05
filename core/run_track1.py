"""Run a Track 1 experiment over all 90 language pairs, with 20 questions per pair."""
import argparse
from importlib import import_module
import os
from pathlib import Path
import subprocess
import sys

from clas.track1.common import ENGINE_ENV

STAGES = ('prepare', 'extract', 'generate', 'score', 'summarize')
EXPERIMENTS = {
    'llama': ('Baseline0', 'Experiment01', 'Experiment02'),
    'tiny': ('Baseline0', 'Pilot01', 'Pilot02', 'Pilot03'),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choices = [f'{model}/{name}' for model, names in EXPERIMENTS.items() for name in names]
    parser.add_argument('experiment', choices=choices)
    parser.add_argument('--run-dir', type=Path, required=True, help='Output directory for this experiment')
    parser.add_argument('--stage', choices=STAGES, help='Run one stage; default: run all stages')
    parser.add_argument('--flores-archive', type=Path)
    parser.add_argument('--questions-arrow', type=Path)
    parser.add_argument('--model-path', type=Path)
    parser.add_argument('--judge-path', type=Path)
    parser.add_argument('--lid-path', type=Path)
    args = parser.parse_args()
    root = args.run_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if args.stage:
        model, name = args.experiment.split('/')
        experiment = import_module(f'track1_{model}.{name}.config').EXPERIMENT
        os.environ.update(ENGINE_ENV)
        os.environ.setdefault('OMP_NUM_THREADS', '4')
        os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
        import_module(f'clas.track1.{args.stage}').run(root, args, experiment)
        return
    for stage in STAGES:
        print(f'== {stage} ==', flush=True)
        subprocess.run([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], '--stage', stage], check=True)


if __name__ == '__main__':
    main()
