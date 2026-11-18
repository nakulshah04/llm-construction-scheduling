"""Download the pinned models on the login node (compute nodes run offline), or verify them.

    python pace/models.py --download [--only small|gemma]
    python pace/models.py --verify

Only configs, tokenizers, templates and safetensors are fetched (no duplicate .bin files).
--verify checks every expected weight file is complete and loads configs and tokenizers
with the hub switched off, exactly as the compute node will.
"""
import argparse
import os
import sys
from pathlib import Path

MODELS = [
    ('small', 'BAAI/bge-base-en-v1.5', 'a5beb1e3e68b9ab74eb54cfd186867f64f240e1a'),
    ('small', 'BAAI/bge-reranker-base', '2cfc18c9415c912f9d8155881c133215df768a70'),
    ('gemma', 'google/gemma-4-31B-it', '842da3794eaa0b77d5f08bae87a17459d91ff475'),
]
PATTERNS = ['*.json', '*.safetensors', '*.txt', '*.model', '*.jinja', 'tokenizer*']


def download(only):
    from huggingface_hub import snapshot_download
    for group, repo, revision in MODELS:
        if only and group != only:
            continue
        print(f'downloading {repo}@{revision[:10]}', flush=True)
        path = snapshot_download(repo, revision=revision, allow_patterns=PATTERNS)
        print(f'  -> {path}', flush=True)


def verify():
    os.environ['HF_HUB_OFFLINE'] = '1'
    from huggingface_hub import snapshot_download
    from transformers import AutoConfig, AutoTokenizer
    problems = []
    for _, repo, revision in MODELS:
        try:
            path = Path(snapshot_download(repo, revision=revision, allow_patterns=PATTERNS, local_files_only=True))
        except Exception as error:   # noqa: BLE001 - report every missing model, then fail
            problems.append(f'{repo}: not in cache ({type(error).__name__})')
            continue
        weights = sorted(path.glob('*.safetensors'))
        size = sum(w.stat().st_size for w in weights)
        index = path / 'model.safetensors.index.json'
        if index.is_file():
            import json
            needed = set(json.loads(index.read_text())['weight_map'].values())
            missing = needed - {w.name for w in weights}
            if missing:
                problems.append(f'{repo}: missing shards {sorted(missing)}')
        if not weights:
            problems.append(f'{repo}: no safetensors')
        AutoConfig.from_pretrained(repo, revision=revision)
        AutoTokenizer.from_pretrained(repo, revision=revision)
        print(f'OK {repo}@{revision[:10]}: {len(weights)} weight files, {size / 1e9:.2f} GB', flush=True)
    if problems:
        print('MODEL CHECK FAILED:\n  ' + '\n  '.join(problems), flush=True)
        sys.exit(1)
    print('MODELS_OK', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--download', action='store_true')
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--only', choices=('small', 'gemma'))
    args = parser.parse_args()
    if args.download:
        download(args.only)
    if args.verify:
        verify()
