"""Score a produced schedule. References are opened only after generation has finished."""
import hashlib
import json
from pathlib import Path

from src.evaluation.diagnostics import diagnose
from src.evaluation.metrics import evaluate, graph_checks
from src.generation.baseline import write_json
from src.generation.ghent import normalize_record, reference_record


def write_metrics(run_dir, schedule, visible, reference_path=None):
    run_dir = Path(run_dir)
    expected = {a["id"]: a["name"] for a in visible["activities"]}
    actual = {a["id"]: a["name"] for a in schedule["activities"]}
    metrics = {"graph_checks": graph_checks(schedule), "input_activity_coverage": {
        "missing_ids": sorted(expected.keys() - actual.keys()),
        "extra_ids": sorted(actual.keys() - expected.keys()),
        "renamed_ids": sorted(k for k in expected.keys() & actual.keys() if expected[k] != actual[k])}}
    provenance, scoring_reference = {}, None
    if reference_path is not None:
        data = Path(reference_path).read_bytes()
        reference = json.loads(data.decode("utf-8-sig"))
        provenance["reference_sha256"] = hashlib.sha256(data).hexdigest()
        if "record_type" in reference:
            provenance["reference_normalizations"] = normalize_record(reference)[1]
            reference = reference_record(reference)
        scoring_reference = reference
        metrics["reference_evaluation"] = evaluate(schedule, scoring_reference)
    write_json(run_dir / "metrics.json", metrics)
    write_json(run_dir / "diagnostics.json", diagnose(schedule, visible, scoring_reference))
    return provenance
