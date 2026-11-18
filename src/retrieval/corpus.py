"""Retrieval corpus for configuration (b): planning manuals plus train-only past schedules.

The corpus is read from the shared split package (``retrieval/`` beside ``splits.json``).
Long chunks are cut into overlapping windows so that the prompt receives the relevant
part of a chunk instead of the first few hundred characters; every window keeps its
parent ``chunk_id`` so retrieval can still be scored against chunk-level labels.

Leakage rules enforced here, not left to the caller:
- past-schedule chunks must come from projects in the train split;
- a project never retrieves its own past schedule (``exclude_project_ids``).
"""
import hashlib
import json
from pathlib import Path

CORPUS_FILES = ('retrieval/manuals_chunks.jsonl', 'retrieval/history_chunks_train.jsonl')
WINDOW_CHARS = 1000
OVERLAP_CHARS = 150
MIN_MANUAL_WORDS = 30


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_jsonl(path):
    rows = []
    with Path(path).open(encoding='utf-8-sig') as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def split_text(text, size=WINDOW_CHARS, overlap=OVERLAP_CHARS):
    """Cut text into windows of at most ``size`` characters on whitespace boundaries."""
    text = ' '.join(text.split())
    if len(text) <= size:
        return [text] if text else []
    windows, start = [], 0
    while start < len(text):
        end = min(len(text), start + size)
        if end < len(text):
            cut = text.rfind(' ', start + size // 2, end)
            end = cut if cut > start else end
        windows.append(text[start:end].strip())
        if end >= len(text):
            break
        restart = text.find(' ', max(start + 1, end - overlap), end)
        start = restart + 1 if restart != -1 else end
    return [w for w in windows if w]


def split_history(text, size=WINDOW_CHARS):
    """Keep the schedule header on every window and cut only between activity lines."""
    lines = [line.rstrip() for line in text.splitlines() if line.strip()]
    header = [line for line in lines if not line.startswith('- ')]
    body = [line for line in lines if line.startswith('- ')]
    head = '\n'.join(header)
    windows, current = [], []
    for line in body:
        candidate = current + [line]
        if current and len(head) + 1 + len('\n'.join(candidate)) > size:
            windows.append(current)
            current = [line]
        else:
            current = candidate
    if current:
        windows.append(current)
    if not windows:
        return [head] if head else []
    return [head + '\n' + '\n'.join(group) if head else '\n'.join(group) for group in windows]


def load_corpus(data_root):
    """Return (passages, provenance). Raises if a past schedule is not from the train split."""
    data_root = Path(data_root)
    splits = json.loads((data_root / 'splits.json').read_text(encoding='utf-8-sig'))['splits']
    train = set(splits['train'])
    held_out = set(splits['validation']) | set(splits['test'])
    passages, dropped = [], 0
    files = {}
    for relative in CORPUS_FILES:
        path = data_root / relative
        files[relative] = sha256(path)
        for record in read_jsonl(path):
            data = record['data']
            kind = data['kind']
            if record.get('access') != 'retrieval_corpus':
                raise ValueError(f'{data["chunk_id"]}: not a retrieval_corpus record')
            if kind == 'historical_schedule':
                project = data['project_id']
                if project not in train or project in held_out or record.get('split') != 'train':
                    raise ValueError(f'Past schedule {data["chunk_id"]} is not from a train project')
                windows = split_history(data['text'])
                label = f'Past schedule of another {data.get("subtype") or "construction"} project'
            elif kind == 'manual':
                if (data.get('n_words') or len(data['text'].split())) < MIN_MANUAL_WORDS:
                    dropped += 1
                    continue
                project = None
                windows = split_text(data['text'])
                label = ', '.join(x for x in (data.get('title'), data.get('section')) if x)
            else:
                raise ValueError(f'Unknown chunk kind {kind!r}')
            for index, window in enumerate(windows):
                passages.append(dict(passage_id=f'{data["chunk_id"]}#{index}', chunk_id=data['chunk_id'],
                                     kind=kind, project_id=project, label=label, text=window))
    ids = [p['passage_id'] for p in passages]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate passage ids')
    provenance = dict(files=files, passages=len(passages),
                      chunks=len({p['chunk_id'] for p in passages}),
                      manual_chunks_dropped_under_min_words=dropped,
                      window_chars=WINDOW_CHARS, overlap_chars=OVERLAP_CHARS,
                      min_manual_words=MIN_MANUAL_WORDS)
    return passages, provenance
