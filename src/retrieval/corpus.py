"""Leakage-safe retrieval corpus (configs b, d, e).

Only `07_test-train/retrieval/{manuals_chunks,history_chunks_train}.jsonl` may be used:
history chunks come from TRAIN projects only. Never use `02_retrieval/history_chunks.jsonl`
(it contains validation/test project schedules). `assert_leakage_safe` enforces this.
"""
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Passage:
    chunk_id: str
    kind: str                # "manual" | "historical_schedule"
    project_id: str = None   # history only
    title: str = None
    section: str = None
    text: str = ""
    subtype: str = None
    n_activities: int = None


def is_garbled(text, threshold=0.4):
    """Some manual chunks are OCR output with letters split apart ('P r e p a r e d')."""
    words = text.split()
    return bool(words) and sum(len(w) == 1 for w in words) / len(words) > threshold


def read_jsonl(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def to_passage(record):
    if record.get("access") != "retrieval_corpus" or "b" not in record.get("configs", []):
        raise ValueError(f"Record {record.get('record_id')} is not an approved retrieval-corpus chunk")
    d = record["data"]
    return Passage(chunk_id=d["chunk_id"], kind=d["kind"], project_id=d.get("project_id"), title=d.get("title"),
                   section=d.get("section"), text=d["text"], subtype=d.get("subtype"), n_activities=d.get("n_activities"))


def assert_leakage_safe(passages, train_ids):
    bad = sorted({p.project_id for p in passages if p.kind == "historical_schedule" and p.project_id not in train_ids})
    if bad:
        raise ValueError(f"Retrieval corpus contains non-train projects (leakage): {bad[:5]}")


def load_corpus(data_root, drop_garbled=True):
    data_root = Path(data_root)
    train_ids = set(json.loads((data_root / "splits.json").read_text(encoding="utf-8-sig"))["splits"]["train"])
    folder = data_root / "retrieval"
    manuals = [to_passage(r) for r in read_jsonl(folder / "manuals_chunks.jsonl")]
    history = [to_passage(r) for r in read_jsonl(folder / "history_chunks_train.jsonl")]
    if drop_garbled:
        manuals = [p for p in manuals if not is_garbled(p.text)]
    passages = manuals + history
    assert_leakage_safe(passages, train_ids)
    return passages
