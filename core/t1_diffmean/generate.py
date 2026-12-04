"""Generate all 20 answers in each of the 90 directions for each method."""
from clas_style.common import objsha

from .common import (ALPHA, ASSETS, IDS, LAYER, MAX_MODEL_LEN, MAX_TOKENS, METHODS,
                     PAIRS, SEED, check, read, sha, verify_inputs, write)
from .extract import verify_vectors


def run(root, _args):
    inputs = verify_inputs(root)
    vectors = verify_vectors(root)
    pending = []
    for method in METHODS:
        for source, target in PAIRS:
            pair = f'{source}_to_{target}'
            dest = root / f'generation/{method}/{pair}.json'
            if dest.exists():
                read_pair(root, method, source, target)
            else:
                pending.append((method, source, pair, dest))
    if not pending:
        return

    import torch
    from vllm import LLM, SamplingParams
    from clas_style.adapter import install, remove

    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = LLM(model=inputs['model_path'], tensor_parallel_size=1, dtype='bfloat16',
                seed=SEED, max_model_len=MAX_MODEL_LEN, gpu_memory_utilization=0.9,
                trust_remote_code=True, enforce_eager=True, enable_prefix_caching=False,
                enable_chunked_prefill=True, max_num_seqs=4, max_num_batched_tokens=8192)
    tok = model.get_tokenizer()
    check(objsha(tok.chat_template) == ASSETS['chat_template_sha256'], 'Unexpected generation chat template')
    cfg = model.llm_engine.vllm_config
    check(type(model.llm_engine.engine_core).__name__ == 'InprocClient', 'Expected in-process vLLM engine')
    check(cfg.scheduler_config.chunked_prefill_enabled and not cfg.cache_config.enable_prefix_caching,
          'Unexpected prefill or prefix cache settings')
    sampling = SamplingParams(temperature=0, seed=SEED, max_tokens=MAX_TOKENS)
    stop_check = SamplingParams(temperature=0, seed=SEED, max_tokens=MAX_TOKENS)
    stop_check.update_from_generation_config(model.llm_engine.processor.generation_config_fields, tok.eos_token_id)
    check(sorted(stop_check.all_stop_token_ids) == [128001, 128008, 128009], 'Unexpected stop tokens')
    for method, source, pair, dest in pending:
        questions = read(root / f'data/questions_{source}.json')
        messages = [[{'role': 'user', 'content': r['question']}] for r in questions]
        vector = f'vectors/{method}/{pair}.pt'
        model.collective_rpc(install, args=(LAYER, str(root / vector), ALPHA, False))
        try:
            outputs = model.chat(messages, sampling_params=sampling, use_tqdm=False)
        finally:
            report = model.collective_rpc(remove)[0]
        check(report['hooks_removed'] and not report['pending'], f'Hook was not removed cleanly: {pair}')
        check(bool(report['evidence']) and all(row['next_layer_merged_residual_exact'] for row in report['evidence']),
              f'Next layer did not receive the expected intervention: {pair}')
        check(len(outputs) == len(IDS), f'Incomplete generation: {pair}')
        rows = []
        for question, out in zip(questions, outputs):
            answer = out.outputs[0]
            tokens = list(answer.token_ids)
            check(list(out.prompt_token_ids) == question['prompt_token_ids'], f'Prompt mismatch: {pair}')
            check(len(tokens) <= MAX_TOKENS and report['per_request_real_rows'][out.request_id]
                  == len(out.prompt_token_ids) + len(tokens) - 1, f'Unexpected intervention coverage: {pair}')
            rows.append({**question, 'output': answer.text, 'output_token_ids': tokens,
                         'finish_reason': answer.finish_reason})
        write(dest, {'method': method, 'pair': pair, 'vector_sha256': vectors['files'][vector], 'rows': rows})
        print(f'{method} {pair}: {len(rows)} answers', flush=True)


def read_pair(root, method, source, target):
    pair = f'{source}_to_{target}'
    record = read(root / f'generation/{method}/{pair}.json')
    questions = read(root / f'data/questions_{source}.json')
    rows = record['rows']
    check(record['method'] == method and record['pair'] == pair, f'Generation file identity mismatch: {pair}')
    check(record['vector_sha256'] == sha(root / f'vectors/{method}/{pair}.pt'), f'Generation vector mismatch: {pair}')
    check(tuple(r['semantic_id'] for r in rows) == IDS, f'Generation ID coverage mismatch: {pair}')
    check(all(all(row[k] == value for k, value in q.items()) for row, q in zip(rows, questions)),
          f'Generated question differs from prepared question: {pair}')
    return rows
