"""Generate from every direction using its experiment's layer, vector and strength."""
from importlib import import_module
from math import isclose

from clas.runtime import objsha

from .common import MAX_MODEL_LEN, MAX_TOKENS, SEED, check, read, sha, verify_inputs, write
from .extract import verify_vectors


def run(root, _args, experiment):
    inputs = verify_inputs(root, experiment)
    vectors = verify_vectors(root, experiment)
    import torch
    from vllm import LLM, SamplingParams

    spec = experiment.model
    adapter = import_module(spec.adapter)
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = LLM(model=inputs['model_path'], tensor_parallel_size=1, dtype='bfloat16',
                seed=SEED, max_model_len=MAX_MODEL_LEN, gpu_memory_utilization=0.9,
                trust_remote_code=True, enforce_eager=True, enable_prefix_caching=False,
                enable_chunked_prefill=True, max_num_seqs=4, max_num_batched_tokens=8192)
    tok = model.get_tokenizer()
    check(objsha(tok.chat_template) == spec.template_hash, 'Unexpected generation chat template')
    cfg = model.llm_engine.vllm_config
    check(type(model.llm_engine.engine_core).__name__ == 'InprocClient', 'Expected in-process vLLM engine')
    scheduler = cfg.scheduler_config
    check(scheduler.chunked_prefill_enabled and not cfg.cache_config.enable_prefix_caching
          and scheduler.max_num_seqs == 4 and scheduler.max_num_batched_tokens == 8192,
          'Unexpected scheduler or cache settings')
    sampling = SamplingParams(temperature=0, seed=SEED, max_tokens=MAX_TOKENS)
    stop_check = SamplingParams(temperature=0, seed=SEED, max_tokens=MAX_TOKENS)
    stop_check.update_from_generation_config(model.llm_engine.processor.generation_config_fields, tok.eos_token_id)
    check(tuple(sorted(stop_check.all_stop_token_ids)) == spec.stop_ids, 'Unexpected stop tokens')

    if experiment.track == 't2':
        # Compare conditions on the same pair consecutively, as in the Track 2 runs.
        schedule = ((case, source, target) for source, target in experiment.pairs
                    for case in experiment.conditions)
    else:
        schedule = ((case, source, target) for case in experiment.conditions
                    for source, target in experiment.pairs)
    for case, source, target in schedule:
        pair = f'{source}_to_{target}'
        vector = f'vectors/{case.name}/{pair}.pt'
        path = root / vector
        saved = torch.load(path, map_location='cpu', weights_only=True)
        alpha = case.alpha(saved)
        questions = read(root / f'data/questions_{source}.json')
        check(tuple(q['semantic_id'] for q in questions) == experiment.question_ids,
              f'Incomplete prepared questions: {pair}')
        vector_sha = vectors['files'][vector]
        batch_size = experiment.generation_batch_size
        rows = []
        for offset in range(0, len(questions), batch_size):
            batch = questions[offset:offset + batch_size]
            rows.extend(generate_batch(model, adapter, spec, case, pair, path, vector_sha, alpha, batch, sampling))
        write(root / f'generation/{case.name}/{pair}.json',
              {'method': case.name, 'pair': pair, 'block': case.block, 'alpha': alpha,
               'vector_sha256': vector_sha, 'rows': rows})
        print(f'{case.name} {pair}: {len(rows)} answers', flush=True)


def generate_batch(model, adapter, spec, case, pair, path, vector_sha, alpha, questions, sampling):
    messages = [[{'role': 'user', 'content': row['question']}] for row in questions]
    model.collective_rpc(adapter.install, args=(case.block, str(path), alpha, False))
    try:
        outputs = model.chat(messages, sampling_params=sampling, use_tqdm=False)
    finally:
        report = model.collective_rpc(adapter.remove)[0]
    check(report['hooks_removed'] and not report['pending'], f'Hook removal failed: {pair}')
    check(report['evidence'] and all(row[spec.evidence_key] for row in report['evidence']),
          f'Next layer did not receive the expected intervention: {pair}')
    if spec.model_type == 'cohere2':
        check(report['layer'] == case.block and report['alpha'] == alpha
              and report['vector_sha256'] == vector_sha
              and all(isclose(row['delta_norm'], alpha, rel_tol=.004) for row in report['evidence']),
              f'Unexpected Tiny hook parameters: {pair}')
    check(len(outputs) == len(questions), f'Incomplete generation: {pair}')
    rows = []
    for question, out in zip(questions, outputs):
        answer = out.outputs[0]
        tokens = list(answer.token_ids)
        check(list(out.prompt_token_ids) == question['prompt_token_ids'], f'Prompt mismatch: {pair}')
        check(len(tokens) <= MAX_TOKENS and report['per_request_real_rows'][out.request_id]
              == len(out.prompt_token_ids) + len(tokens) - 1, f'Unexpected hook coverage: {pair}')
        rows.append({**question, 'output': answer.text, 'output_token_ids': tokens,
                     'finish_reason': answer.finish_reason})
    return rows


def read_pair(root, experiment, method, source, target):
    pair = f'{source}_to_{target}'
    record = read(root / f'generation/{method}/{pair}.json')
    questions = read(root / f'data/questions_{source}.json')
    rows = record['rows']
    case = next(case for case in experiment.conditions if case.name == method)
    check(record['method'] == method and record['pair'] == pair and record['block'] == case.block,
          f'Generation file identity mismatch: {pair}')
    check(record['vector_sha256'] == sha(root / f'vectors/{method}/{pair}.pt'), f'Vector mismatch: {pair}')
    check(tuple(r['semantic_id'] for r in rows) == tuple(q['semantic_id'] for q in questions)
          == experiment.question_ids,
          f'Generation ID coverage mismatch: {pair}')
    check(all(all(row[k] == value for k, value in question.items()) for row, question in zip(rows, questions)),
          f'Generated question differs from prepared question: {pair}')
    return rows
