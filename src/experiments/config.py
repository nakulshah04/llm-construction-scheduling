"""Experiment configs: small JSON files in configs/experiments/ naming one pipeline approach."""
import hashlib
import json
from pathlib import Path

ALLOWED = {"name", "approach", "prompt_version", "retrieval", "validation", "params", "description"}
DEFAULTS = {"prompt_version": "v3", "retrieval": None, "validation": None, "params": {}, "description": ""}


def load_config(path):
    config = {**DEFAULTS, **json.loads(Path(path).read_text(encoding="utf-8"))}
    unknown = set(config) - ALLOWED
    if unknown:
        raise ValueError(f"Unknown config keys: {sorted(unknown)}")
    for key in ("name", "approach"):
        if not isinstance(config.get(key), str) or not config[key]:
            raise ValueError(f"Config requires a nonempty {key}")
    return config


def config_sha256(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
