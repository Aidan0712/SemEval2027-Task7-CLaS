"""Run the complete comparison, unloading each model between GPU stages."""
import argparse
import importlib
import os
from pathlib import Path
import subprocess
import sys

from .common import ENGINE_ENV

STAGES = ('prepare', 'extract', 'generate', 'score', 'summarize')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--stage', choices=STAGES, help='Run one stage; default: run all stages')
    parser.add_argument('--flores-archive', type=Path, help='Optional original FLORES-200 archive')
    parser.add_argument('--questions-arrow', type=Path, help='Optional original CLaS-Bench dataset Arrow file')
    parser.add_argument('--model-path', type=Path, help='Optional local Llama snapshot')
    parser.add_argument('--judge-path', type=Path, help='Optional local Qwen snapshot')
    parser.add_argument('--lid-path', type=Path, help='Optional local fastText model.bin')
    args = parser.parse_args()
    root = args.run_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if args.stage:
        os.environ.update(ENGINE_ENV)
        os.environ.setdefault('OMP_NUM_THREADS', '4')
        os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
        importlib.import_module(f't1_diffmean.{args.stage}').run(root, args)
        return
    for stage in STAGES:
        print(f'== {stage} ==', flush=True)
        subprocess.run([sys.executable, '-m', 't1_diffmean', *sys.argv[1:], '--stage', stage], check=True)


if __name__ == '__main__':
    main()
