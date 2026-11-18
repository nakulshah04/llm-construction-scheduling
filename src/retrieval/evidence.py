"""Choose a fixed-size evidence set for one project from per-activity retrieval.

Every activity is a query (``activity name. Work package: group name.``). Passages are
ranked inside each WBS group by summed reciprocal rank over that group's activities,
then taken round-robin across groups (largest group first) until the token budget is
full, so evidence is spread over the work packages instead of piling onto one trade.
At most ``MAX_WINDOWS_PER_CHUNK`` windows of one source chunk are used.
"""
from collections import defaultdict

BUDGET_TOKENS = 3000
MAX_WINDOWS_PER_CHUNK = 2
PROMPT_TOKEN_CEILING = 11900   # the shared engine refuses prompts over 12,000 tokens
HEADER = 'Retrieved passages (reference material from manuals and other projects):'


def render(number, passage):
    return f'[E{number}] {passage["label"]}\n{passage["text"]}'


def render_block(passages):
    """The text appended to the configuration (a) user message; empty list gives ''."""
    if not passages:
        return ''
    return HEADER + '\n\n' + '\n\n'.join(render(n, p) for n, p in enumerate(passages, 1))


def activity_queries(visible):
    names = {g['id']: g['name'] for g in visible.get('wbs_groups', [])}
    queries = []
    for activity in visible['activities']:
        group = activity.get('wbs')
        text = activity['name'].strip()
        if group in names:
            text = f'{text}. Work package: {names[group]}.'
        queries.append((activity['id'], group, text))
    return queries


def select(visible, results, passages, count_tokens, budget):
    """Pick passages for one project. ``results`` aligns with ``activity_queries(visible)``."""
    queries = activity_queries(visible)
    group_scores = defaultdict(lambda: defaultdict(float))
    group_sizes = defaultdict(int)
    for (activity_id, group, _), hits in zip(queries, results):
        group_sizes[group] += 1
        for rank, (index, _score) in enumerate(hits):
            group_scores[group][index] += 1.0 / (rank + 1)
    order = sorted(group_sizes, key=lambda g: (-group_sizes[g], str(g)))
    queues = {g: [i for i, _ in sorted(group_scores[g].items(), key=lambda x: (-x[1], x[0]))] for g in order}
    chosen, per_chunk, picked_by = [], defaultdict(int), defaultdict(list)
    used = count_tokens(HEADER)
    full = False
    while not full:
        added = False
        for group in order:
            queue = queues[group]
            while queue:
                index = queue.pop(0)
                passage = passages[index]
                if index in picked_by:
                    picked_by[index].append(group)
                    continue
                if per_chunk[passage['chunk_id']] >= MAX_WINDOWS_PER_CHUNK:
                    continue
                cost = count_tokens('\n\n' + render(len(chosen) + 1, passage))
                if used + cost > budget:
                    full = True   # keep the order stable: stop at the first passage that does not fit
                    break
                chosen.append(index)
                per_chunk[passage['chunk_id']] += 1
                picked_by[index].append(group)
                used += cost
                added = True
                break
            if full:
                break
        if not added:
            break
    selected = [dict(evidence_id=f'E{n}', passage_id=passages[i]['passage_id'], chunk_id=passages[i]['chunk_id'],
                     kind=passages[i]['kind'], label=passages[i]['label'], text=passages[i]['text'],
                     groups=[g for g in picked_by[i] if g is not None])
                for n, i in enumerate(chosen, 1)]
    block = render_block([dict(label=s['label'], text=s['text']) for s in selected])
    return dict(project_id=visible['project_id'], budget_tokens=budget,
                used_tokens=count_tokens(block) if block else 0, query_count=len(queries),
                passages=selected,
                activity_hits={activity_id: [[passages[i]['passage_id'], round(score, 4)] for i, score in hits]
                               for (activity_id, _, _), hits in zip(queries, results)})
