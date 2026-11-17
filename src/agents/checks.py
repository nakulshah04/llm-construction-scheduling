"""Structural checks the orchestrator uses to decide which worker must revise what (no LLM involved).

These are internal consistency/coverage checks, not the constraint validation of config e
(temporal feasibility, resource capacity), which lives in src/validation.
"""


def duplicate_edges(edges):
    seen, dups = set(), []
    for e in edges:
        key = (e["predecessor"], e["successor"], e["type"])
        if key in seen:
            dups.append(key)
        seen.add(key)
    return dups


def find_cycle(edges):
    """Return one directed cycle as a list of activity IDs [a, b, ..., a], or None."""
    graph = {}
    for e in edges:
        graph.setdefault(e["predecessor"], set()).add(e["successor"])
    state, stack = {}, []

    def visit(node):
        state[node] = 1
        stack.append(node)
        for nxt in sorted(graph.get(node, ())):
            if state.get(nxt) == 1:
                return stack[stack.index(nxt):] + [nxt]
            if state.get(nxt) is None:
                found = visit(nxt)
                if found:
                    return found
        stack.pop()
        state[node] = 2
        return None

    for node in sorted(graph):
        if state.get(node) is None:
            found = visit(node)
            if found:
                return found
    return None


def isolated_activities(activity_ids, edges):
    touched = {e["predecessor"] for e in edges} | {e["successor"] for e in edges}
    return [i for i in activity_ids if i not in touched]


def missing_ids(activity_ids, rows):
    return [i for i in activity_ids if i not in rows]
