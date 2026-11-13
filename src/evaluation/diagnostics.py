"""Explain errors after generation without repairing predictions or changing scores."""
from collections import Counter, defaultdict

from src.evaluation.metrics import set_scores
from src.generation.schema import validate_schedule


def diagnose(predicted, visible, reference=None):
    validate_schedule(predicted, visible['project_id'])
    names = {a['id']: a['name'] for a in visible['activities']}
    rows = {a['id']: a for a in predicted['activities']}
    edges = {(e['predecessor'], e['successor'], e['type']) for e in predicted['dependencies']}
    connected = {node for a, b, _ in edges for node in (a, b)}
    repeated = defaultdict(list)
    for a in visible['activities']:
        repeated[(a['name'].strip().casefold(), a.get('wbs'))].append(a['id'])
    result = {
        'purpose': 'Post-generation diagnostics only; original predictions and official scores unchanged.',
        'isolated_activity_ids': sorted(rows.keys() - connected),
        'missing_duration_ids': sorted(k for k, a in rows.items() if a['duration_days'] is None),
        'duplicate_input_names_same_wbs': [ids for ids in repeated.values() if len(ids) > 1],
        'empty_resources_with_missing_catalogue': sorted(k for k, a in rows.items()
            if a['resources'] == [] and not visible.get('resource_pool')),
        'resource_warning': 'An absent catalogue does not mean no resources are needed. Review [] versus null; no automatic correction.',
        'predicted_relation_types': dict(Counter(t for _, _, t in edges)),
    }
    if reference is None:
        return result
    validate_schedule(reference, visible['project_id'])
    actual = {a['id']: a for a in reference['activities']}
    ref_edges = {(e['predecessor'], e['successor'], e['type']) for e in reference['dependencies']}
    ref_pairs = {(a, b) for a, b, _ in ref_edges}
    adjacency = defaultdict(set)
    for a, b in ref_pairs:
        adjacency[a].add(b)

    def reachable(a, b):
        todo, seen = [a], set()
        while todo:
            node = todo.pop()
            if node == b:
                return True
            if node not in seen:
                seen.add(node)
                todo.extend(adjacency[node] - seen)
        return False

    def label(edge):
        a, b, kind = edge
        return dict(predecessor=a, predecessor_name=names.get(a, a),
                    successor=b, successor_name=names.get(b, b), type=kind)

    extras = []
    for a, b, kind in sorted(edges - ref_edges):
        category = ('wrong_relation_type' if (a, b) in ref_pairs else
                    'reversed_reference_pair' if (b, a) in ref_pairs else
                    'reference_path_but_not_direct_edge' if reachable(a, b) else
                    'no_reference_path')
        extras.append(dict(label((a, b, kind)), category=category))
    durations = []
    for key in sorted(rows.keys() & actual.keys()):
        p, r = rows[key]['duration_days'], actual[key]['duration_days']
        if p is not None and r is not None:
            durations.append(dict(id=key, name=names.get(key, key), predicted_days=p,
                reference_days=r, signed_error_days=p-r, absolute_error_days=abs(p-r)))
    result.update(
        untyped_direct_edges=set_scores({(a, b) for a, b, _ in edges}, ref_pairs),
        reference_relation_types=dict(Counter(t for _, _, t in ref_edges)),
        extra_edges=extras,
        extra_edge_categories=dict(Counter(e['category'] for e in extras)),
        missing_edges=[label(e) for e in sorted(ref_edges - edges)],
        duration_errors=sorted(durations, key=lambda d: (-d['absolute_error_days'], d['id'])),
        reachability_note='Direction-only graph diagnostic. Paths with SS/FF/SF/lags are not necessarily equivalent temporal constraints; not an alternative benchmark score.')
    return result
