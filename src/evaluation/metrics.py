"""Starter metrics: shared activity IDs only, not canonical semantic alignment."""

from collections import deque
from src.generation.schema import validate_schedule
from src.evaluation.temporal import earliest_schedule


def resource_names(resources):
    return {r['name'] if isinstance(r, dict) else r for r in resources}


def set_scores(predicted, reference):
    true_positive = len(predicted & reference)
    # Both empty means agreement; one empty means no matching positive items.
    precision = true_positive / len(predicted) if predicted else float(not reference)
    recall = true_positive / len(reference) if reference else float(not predicted)
    return {"precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            "predicted_count": len(predicted), "reference_count": len(reference),
            "matched_count": true_positive}


def graph_checks(schedule):
    """Detect directed cycles only; this is not temporal/resource feasibility."""
    validate_schedule(schedule)
    adjacency = {row["id"]: set() for row in schedule["activities"]}
    for edge in schedule["dependencies"]:
        adjacency[edge["predecessor"]].add(edge["successor"])
    indegree = dict.fromkeys(adjacency, 0)
    for successors in adjacency.values():
        for successor in successors:
            indegree[successor] += 1
    ready = deque(node for node, degree in indegree.items() if degree == 0)
    visited = 0
    while ready:
        node = ready.popleft()
        visited += 1
        for successor in adjacency[node]:
            indegree[successor] -= 1
            if indegree[successor] == 0:
                ready.append(successor)
    return {"has_directed_cycle": visited != len(adjacency)}


def evaluate(predicted, reference):
    validate_schedule(reference)
    validate_schedule(predicted, reference["project_id"])
    pred = {row["id"]: row for row in predicted["activities"]}
    ref = {row["id"]: row for row in reference["activities"]}
    common = pred.keys() & ref.keys()
    duration_ids = {key for key in ref if ref[key]["duration_days"] is not None}
    pairs = [(pred[key]["duration_days"], ref[key]["duration_days"])
             for key in common & duration_ids if pred[key]["duration_days"] is not None]
    resource_ids = {key for key in ref if ref[key]["resources"] is not None}
    resource_matches = sum(
        key in pred and pred[key]["resources"] is not None
        and resource_names(pred[key]["resources"]) == resource_names(ref[key]["resources"])
        for key in resource_ids)
    def edges(schedule):
        return {(edge["predecessor"], edge["successor"], edge["type"])
                for edge in schedule["dependencies"]}
    quantities = []
    quantity_count = 0
    for key, row in ref.items():
        actual = {r['name']: r['qty'] for r in row['resources'] or []
                  if isinstance(r, dict) and r['qty'] is not None}
        estimated = {r['name']: r['qty'] for r in pred.get(key, {}).get('resources') or []
                     if isinstance(r, dict) and r['qty'] is not None}
        quantity_count += len(actual)
        quantities.extend((estimated[name], value) for name, value in actual.items() if name in estimated)
    def lags(schedule):
        return {(e['predecessor'], e['successor'], e['type']): e['lag_days'] for e in schedule['dependencies']}
    pl, rl = lags(predicted), lags(reference)
    lag_errors = [abs(pl[k]-rl[k]) for k in pl.keys() & rl.keys()]
    pt, rt = earliest_schedule(predicted), earliest_schedule(reference)
    comparable = pt['status'] == rt['status'] == 'ok' and pred.keys() == ref.keys()
    critical_scores = set_scores(set(pt['critical_activity_ids']), set(rt['critical_activity_ids'])) if comparable else None
    return {
        "alignment": "exact_shared_activity_ids",
        "activities": set_scores(set(pred), set(ref)),
        "typed_edges_ignoring_lag": set_scores(edges(predicted), edges(reference)),
        "duration_mae_days": sum(abs(p-r) for p, r in pairs) / len(pairs) if pairs else None,
        "duration_smape_percent": sum(200 * abs(p-r) / (abs(p)+abs(r)) if p or r else 0
                                      for p, r in pairs) / len(pairs) if pairs else None,
        "duration_pair_count": len(pairs),
        "duration_reference_count": len(duration_ids),
        "duration_prediction_coverage": len(pairs) / len(duration_ids) if duration_ids else None,
        "resource_exact_set_accuracy": resource_matches / len(resource_ids) if resource_ids else None,
        "resource_reference_count": len(resource_ids),
        "resource_quantity_mae": sum(abs(p-r) for p,r in quantities)/len(quantities) if quantities else None,
        "resource_quantity_pair_count": len(quantities),
        "resource_quantity_reference_count": quantity_count,
        "resource_quantity_coverage": len(quantities)/quantity_count if quantity_count else None,
        "lag_mae_days": sum(lag_errors)/len(lag_errors) if lag_errors else None,
        "lag_pair_count": len(lag_errors),
        "precedence_timing": {'prediction': pt, 'reference': rt,
            'makespan_absolute_error_days': abs(pt['makespan_days']-rt['makespan_days']) if comparable else None,
            'critical_activity_overlap': critical_scores},
        "fixed_id_node_edge_edit_count": len(pred.keys() ^ ref.keys()) + len(edges(predicted) ^ edges(reference)),
        "graph_checks": graph_checks(predicted),
    }
