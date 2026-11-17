"""Deterministic partition of a project's activities into bins for hierarchical generation.

1. Group activities by WBS group id (activities without one form "ungrouped").
2. Order groups by (top ancestor in the WBS tree, first appearance) so siblings stay adjacent.
3. Split any group larger than `max_size` into balanced slices in input-list order. The list order carries no
   chronology claim; it is only the sole proximity signal when a project has one flat WBS group (recorded in notes).
4. Pack consecutive units into bins of at most `target` activities (a unit is never split further).
"""


def top_ancestor(group_id, parents):
    seen = set()
    while parents.get(group_id) and parents[group_id] not in seen:
        seen.add(group_id)
        group_id = parents[group_id]
    return group_id


def split_balanced(items, max_size):
    parts = -(-len(items) // max_size)
    size = -(-len(items) // parts)
    return [items[i:i + size] for i in range(0, len(items), size)]


def partition(visible, target=30, max_size=45):
    names = {g["id"]: g.get("name", g["id"]) for g in visible.get("wbs_groups", [])}
    parents = {g["id"]: g.get("parent") for g in visible.get("wbs_groups", [])}
    order, members = [], {}
    for a in visible["activities"]:
        key = a.get("wbs") or "ungrouped"
        if key not in members:
            order.append(key)
            members[key] = []
        members[key].append(a["id"])
    first = {key: i for i, key in enumerate(order)}
    root_rank = {}
    for key in order:
        root = top_ancestor(key, parents)
        root_rank[root] = min(root_rank.get(root, first[key]), first[key])
    ranked = sorted(order, key=lambda k: (root_rank[top_ancestor(k, parents)], first[k]))
    notes, units = [], []
    for key in ranked:
        ids = members[key]
        label = names.get(key, key)
        if len(ids) > max_size:
            slices = split_balanced(ids, max_size)
            notes.append(f"group {key} ({len(ids)} activities) split into {len(slices)} slices by list order")
            units += [(f"{label} part {i + 1}/{len(slices)}", s) for i, s in enumerate(slices)]
        else:
            units.append((label, ids))
    bins, current = [], None
    for label, ids in units:
        if current and len(current["ids"]) + len(ids) <= target:
            current["ids"] += ids
            current["labels"].append(label)
        else:
            current = {"ids": list(ids), "labels": [label]}
            bins.append(current)
    result = [{"index": i, "label": "; ".join(b["labels"][:4]) + (f"; +{len(b['labels']) - 4} more" if len(b["labels"]) > 4 else ""),
               "ids": b["ids"]} for i, b in enumerate(bins)]
    assert sorted(i for b in result for i in b["ids"]) == sorted(a["id"] for a in visible["activities"])
    return result, notes
