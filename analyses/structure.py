"""Edge-level helpers for generate_metrics.py.

A schedule's dependencies are compared as typed edges (predecessor, successor, type), which is
the official scoring unit; lag is ignored. "Directed" drops the relationship type, and
"undirected" also drops the direction.
"""
from collections import defaultdict

from src.evaluation.diagnostics import diagnose
from src.evaluation.metrics import set_scores

PREDICTED_CATEGORIES = [
    "exact_match",
    "wrong_type",
    "reversed_direct",
    "indirect_same_direction",
    "indirect_reversed",
    "unmatched",
]

OMISSION_CATEGORIES = [
    "type_mismatch",
    "predicted_reversed",
    "implied_by_predicted_path",
    "endpoint_isolated_in_prediction",
    "not_predicted",
]


def typed_edges(schedule):
    """Return {(predecessor, successor, type): lag_days} for a schedule."""
    edges = {}
    for dependency in schedule["dependencies"]:
        edge = (dependency["predecessor"], dependency["successor"], dependency["type"])
        edges[edge] = dependency["lag_days"]
    return edges


def edge_counts(predicted, reference):
    """Predicted, reference and matched counts at the undirected, directed and typed levels.

    The counts come from the official set_scores().
    """
    predicted_edges = set(typed_edges(predicted))
    reference_edges = set(typed_edges(reference))

    levels = {
        # activity association only: {a, b}
        "undirected": (
            {frozenset(edge[:2]) for edge in predicted_edges},
            {frozenset(edge[:2]) for edge in reference_edges},
        ),
        # association and direction: (a, b)
        "directed": (
            {edge[:2] for edge in predicted_edges},
            {edge[:2] for edge in reference_edges},
        ),
        # association, direction and relationship type: (a, b, type)
        "typed": (predicted_edges, reference_edges),
    }

    counts = {}
    for level, (predicted_set, reference_set) in levels.items():
        scores = set_scores(predicted_set, reference_set)
        counts[level] = (
            scores["predicted_count"],
            scores["reference_count"],
            scores["matched_count"],
        )
    return counts


def reachable_from(edges, start):
    """Return the activities reachable from `start` along directed edges (paths of length >= 1)."""
    successors = defaultdict(set)
    for predecessor, successor, *_ in edges:
        successors[predecessor].add(successor)

    seen = set()
    stack = list(successors[start])
    while stack:
        node = stack.pop()
        if node not in seen:
            seen.add(node)
            stack.extend(successors[node])
    return seen


def classify_predicted_edges(predicted, reference, visible):
    """Return {predicted edge: category}. The first rule that applies wins:

    1. exact_match              the typed edge is in the reference
    2. wrong_type               the same ordered pair is in the reference with another type
    3. reversed_direct          the reversed pair is a reference edge
    4. indirect_same_direction  the reference has a longer path a -> b
    5. indirect_reversed        the reference has a path b -> a
    6. unmatched                none of the above (not necessarily invalid construction logic)

    Rules 2-4 come from the official diagnose(); rule 5 splits its "no_reference_path" case.
    """
    diagnose_to_category = {
        "wrong_relation_type": "wrong_type",
        "reversed_reference_pair": "reversed_direct",
        "reference_path_but_not_direct_edge": "indirect_same_direction",
    }
    reference_edges = typed_edges(reference)

    categories = {}
    for edge in typed_edges(predicted):
        if edge in reference_edges:
            categories[edge] = "exact_match"

    for row in diagnose(predicted, visible, reference)["extra_edges"]:
        edge = (row["predecessor"], row["successor"], row["type"])
        predecessor, successor = edge[0], edge[1]
        if row["category"] in diagnose_to_category:
            categories[edge] = diagnose_to_category[row["category"]]
        elif predecessor in reachable_from(reference_edges, successor):
            categories[edge] = "indirect_reversed"
        else:
            categories[edge] = "unmatched"
    return categories


def classify_omissions(predicted, reference):
    """Return {reference edge that was not predicted exactly: category}. First rule wins:

    1. type_mismatch                    the same ordered pair was predicted with another type
    2. predicted_reversed               the reversed pair was predicted
    3. implied_by_predicted_path        the prediction has a longer path a -> b
    4. endpoint_isolated_in_prediction  an endpoint has no predicted edge at all
    5. not_predicted                    none of the above
    """
    predicted_edges = typed_edges(predicted)
    predicted_pairs = {edge[:2] for edge in predicted_edges}
    connected_activities = {activity for pair in predicted_pairs for activity in pair}

    categories = {}
    for predecessor, successor, kind in typed_edges(reference):
        edge = (predecessor, successor, kind)
        if edge in predicted_edges:
            continue

        if (predecessor, successor) in predicted_pairs:
            categories[edge] = "type_mismatch"
        elif (successor, predecessor) in predicted_pairs:
            categories[edge] = "predicted_reversed"
        elif successor in reachable_from(predicted_edges, predecessor):
            categories[edge] = "implied_by_predicted_path"
        elif predecessor not in connected_activities or successor not in connected_activities:
            categories[edge] = "endpoint_isolated_in_prediction"
        else:
            categories[edge] = "not_predicted"
    return categories


def wbs_scope(edge, groups):
    """Return 'within' if both activities share a WBS group, otherwise 'cross'.

    Returns 'unknown' if either activity has no WBS group.
    """
    group_a = groups.get(edge[0])
    group_b = groups.get(edge[1])
    if group_a is None or group_b is None:
        return "unknown"
    if group_a == group_b:
        return "within"
    return "cross"


def degrees(activity_ids, edges):
    """Return in-degree, out-degree (over directed pairs) and the set of isolated activities."""
    in_degree = dict.fromkeys(activity_ids, 0)
    out_degree = dict.fromkeys(activity_ids, 0)

    directed_pairs = {edge[:2] for edge in edges}
    for predecessor, successor in directed_pairs:
        out_degree[predecessor] += 1
        in_degree[successor] += 1

    isolated = set()
    for activity in activity_ids:
        if in_degree[activity] == 0 and out_degree[activity] == 0:
            isolated.add(activity)
    return in_degree, out_degree, isolated
