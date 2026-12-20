"""Prepare the required FLORES corpora and aligned CLaS-Bench questions."""
import hashlib
import shutil
import tarfile
from urllib.request import urlopen

from clas import languages as L
from clas.runtime import objsha

from .common import (ASSETS, MAX_MODEL_LEN, MAX_TOKENS, check,
                     resolve_model, sha, verify_inputs, write)

FLORES_URL = 'https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz'
CLAS_DATASET = 'DGurgurov/CLaS-Bench'


def read_flores(archive, languages):
    check(sha(archive) == ASSETS['flores_archive_sha256'], 'FLORES-200 archive checksum mismatch')
    with tarfile.open(archive, 'r:gz') as tf:
        for lang in languages:
            code = L.get(lang).flores
            suffix = f'/devtest/{code}.devtest'
            matches = [m for m in tf.getmembers() if m.isfile() and m.name.endswith(suffix)]
            check(len(matches) == 1, f'Expected exactly one FLORES member for {lang}')
            with tf.extractfile(matches[0]) as f:
                texts = f.read().decode('utf8').splitlines()
            check(len(texts) == 1012 and all(t.strip() for t in texts), f'Bad FLORES corpus: {lang}')
            yield lang, texts


def align_questions(rows, experiment):
    hashes = experiment.question_hashes
    ids = experiment.question_ids
    sources = dict.fromkeys(source for source, _ in experiment.pairs)
    languages = {alias: lang for lang in sources for alias in L.clas_codes(lang)}
    groups = {lang: {} for lang in sources}
    for row in rows:
        lang = languages.get(row['language_code'])
        if lang is None:
            continue
        i = int(row['question_id'])
        saved = {'semantic_id': i, 'question_idx': i - 1, 'original_record_id': row['id'],
                 'question': row['question'].strip().replace('\n', ' ')}
        previous = groups[lang].setdefault(i, saved)
        check(saved == previous, f'Conflicting questions for {lang}, semantic ID {i}')
    for lang, rows in groups.items():
        check(all(i in rows for i in ids), f'Missing semantic IDs for {lang}')
        selected = [rows[i] for i in ids]
        digest = hashlib.sha256('\n'.join(r['question'] for r in selected).encode()).hexdigest()
        check(digest == hashes[lang], f'Question text differs from experiment: {lang}')
        yield lang, selected


def load_questions(local_arrow):
    from datasets import Dataset, load_dataset

    if local_arrow is not None:
        return Dataset.from_file(str(local_arrow))
    try:
        return load_dataset(CLAS_DATASET, split='train')
    except Exception as exc:
        raise RuntimeError('Could not load CLaS-Bench; pass its local dataset Arrow file with --questions-arrow') from exc


def run(root, args, experiment):
    from transformers import AutoTokenizer

    if (root / 'inputs.json').exists():
        verify_inputs(root, experiment)
        return
    spec = experiment.model
    model = resolve_model(spec.name, spec.revision, args.model_path)
    tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
    check(objsha(tok.chat_template) == spec.template_hash, 'Chat template differs from experiment')
    check(tok.bos_token_id == spec.bos, 'Unexpected BOS token')
    data = root / 'data'
    data.mkdir(parents=True, exist_ok=True)
    archive = args.flores_archive or data / 'flores200_dataset.tar.gz'
    if args.flores_archive is None and not archive.exists():
        tmp = archive.with_suffix('.download')
        with urlopen(FLORES_URL, timeout=60) as source, tmp.open('wb') as dest:
            shutil.copyfileobj(source, dest)
        check(sha(tmp) == ASSETS['flores_archive_sha256'], 'Downloaded FLORES-200 archive checksum mismatch')
        tmp.replace(archive)
    files = {}
    for lang, texts in read_flores(archive, experiment.languages):
        encoded = []
        for text in texts:
            body = tok.encode(text, add_special_tokens=False)
            check(bool(body) and not set(body).intersection(tok.all_special_ids), f'Invalid FLORES tokens for {lang}')
            encoded.append([tok.bos_token_id, *body[:255]])
        name = f'data/flores_{lang}.json'
        write(root / name, encoded)
        files[name] = sha(root / name)
    for lang, rows in align_questions(load_questions(args.questions_arrow), experiment):
        for row in rows:
            msg = [{'role': 'user', 'content': row['question']}]
            row['prompt_token_ids'] = tok.apply_chat_template(msg, tokenize=True, add_generation_prompt=True)
            check(len(row['prompt_token_ids']) + MAX_TOKENS <= MAX_MODEL_LEN, 'Context overflow')
        name = f'data/questions_{lang}.json'
        write(root / name, rows)
        files[name] = sha(root / name)
    write(root / 'inputs.json', {'model_path': model, 'protocol': experiment.protocol(), 'files': files})
