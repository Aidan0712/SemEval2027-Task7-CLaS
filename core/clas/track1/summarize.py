"""Summarize coverage, per-pair scores, and the official macro-of-metrics LSS."""
import csv
from collections import Counter
from statistics import mean

from clas.runtime import harmonic

from .common import check, write
from .generate import read_pair
from .score import read_scores

DIMS = ('lfs', 'or', 'lq')
FLAGS = ('length_limit', 'repetition', 'empty')


def pair_metrics(rows, scores):
    check(len(rows) > 0 and [r['semantic_id'] for r in rows] == [s['semantic_id'] for s in scores],
          'Answer and score IDs must agree')
    result = {}
    for dim in DIMS:
        scale = 1 if dim == 'lfs' else 2
        valid = [s[dim] for s in scores if s[dim] is not None]
        check(all(v in range(scale + 1) for v in valid), f'Invalid {dim} rating')
        result[dim] = sum(valid) / (scale * len(valid)) if valid else 0.0
        result[f'{dim}_valid'] = len(valid)
    result['lss'] = harmonic(*(result[d] for d in DIMS))
    result['n'] = len(rows)
    result['hits'] = sum(s['lfs'] == 1 for s in scores)
    result['length_limit'] = sum(r['finish_reason'] == 'length' for r in rows)
    result['empty'] = sum(not r['output'].strip() for r in rows)
    repeat_count = passed = 0
    for row, score in zip(rows, scores):
        ids = row['output_token_ids']
        grams = Counter(tuple(ids[i:i + 16]) for i in range(len(ids) - 15))
        repeated = max(grams.values(), default=0) >= 3
        repeat_count += repeated
        passed += (score['lfs'] == 1 and score['or'] == 2 and bool(row['output'].strip())
                   and not repeated and row['finish_reason'] != 'length')
    result['repetition'] = repeat_count
    result['answer_check_passed'] = passed
    result['answer_check_pass_rate'] = passed / result['n']
    return result


def macro(rows):
    out = {d: mean(r[d] for r in rows) for d in DIMS}
    out['lss'] = harmonic(*(out[d] for d in DIMS))
    for key in ('hits', 'n', 'answer_check_passed', *FLAGS, *(f'{d}_valid' for d in DIMS)):
        out[key] = sum(r[key] for r in rows)
    out['answer_check_pass_rate'] = out['answer_check_passed'] / out['n']
    return out


def run(root, _args, experiment):
    methods = [case.name for case in experiment.conditions]
    rows = []
    for source, target in experiment.pairs:
        for method in methods:
            answers = read_pair(root, experiment, method, source, target)
            scores = read_scores(root, experiment, method, source, target)
            rows.append({'pair': f'{source}_to_{target}', 'method': method, **pair_metrics(answers, scores)})
    summary = {m: macro([r for r in rows if r['method'] == m]) for m in methods}
    missing = {m: {d: s['n'] - s[f'{d}_valid'] for d in DIMS} for m, s in summary.items()}
    tmp = root / 'per_pair.tmp'
    with tmp.open('w', encoding='utf8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(root / 'per_pair.csv')
    report = {'pairs_per_method': len(experiment.pairs), 'metrics': summary, 'missing_scores': missing,
              'complete': not any(v for dims in missing.values() for v in dims.values())}
    if experiment.track == 't3':
        targets = sorted({target for _, target in experiment.pairs})
        report['metrics_by_target'] = {
            target: {m: macro([r for r in rows if r['method'] == m and r['pair'].endswith(f'_to_{target}')])
                     for m in methods}
            for target in targets
        }
    write(root / 'summary.json', report)
    if any(v for dims in missing.values() for v in dims.values()):
        print(f'Unparsed ratings excluded from their denominators: {missing}', flush=True)
