"""Agents for the hierarchical approach: a group scheduler (per bin) and a cross-group linker."""
from src.agents.base import AgentSpec
from src.agents.roles import COMMON, parse_dependencies, parse_durations, parse_resources

GROUP_PROMPT = "ROLE: group\n" + COMMON + """
You schedule ONE group of activities of a larger project; other groups are handled by other specialists and a
linker adds links BETWEEN groups later. Input: project context, "group" (the activities you own) and "outline"
(labels of all groups, for orientation only). Return one JSON object with exactly these keys:
{"dependencies": [{"predecessor": "ID", "successor": "ID", "type": "FS", "lag_days": 0.0}],
 "durations": [{"id": "ID", "duration_days": 1.0}],
 "resources": [{"id": "ID", "resources": [{"name": "resource label", "qty": 1.0}]}]}
Rules: dependencies connect ONLY activities of your group (both endpoints in "group"); durations and resources have
exactly one row per group activity. Dependency guidance: consider each activity's immediate enabling work and the
work it enables, check predecessor/successor direction, keep parallel branches where justified, use all four
relation types (FS, SS, FF, SF) when they express the real constraint, do not chain unrelated trades, never force an
edge count, no duplicate (predecessor, successor, type). Durations: nonnegative working days for the whole work
package, null when there is no defensible estimate. Resources: use names from the resource_pool where applicable;
resources:null when unknown (an empty or missing pool does NOT mean no resources); [] only for resource-free work;
do not invent labels or quantities. Check IDs, direction and cycles before answering.
"""

LINK_PROMPT = "ROLE: link\n" + COMMON + """
The project's activities were split into groups and each group was scheduled independently. Your task is ONLY the
dependencies BETWEEN activities of DIFFERENT groups (a link may also join two groups of the same trade across
floors/zones). Input: project context and "groups": each with label, its activities (id, name), "entries" (activities
without an in-group predecessor) and "exits" (without an in-group successor). Return
{"dependencies": [{"predecessor": "ID", "successor": "ID", "type": "FS", "lag_days": 0.0}]}.
Link mainly exits of an earlier phase to entries of the phase that physically depends on it; keep parallel zones
parallel; do not link every pair of groups; include only direct, defensible prerequisites; never repeat in-group
links; no duplicates; check direction and cycles. An empty list is allowed only after considering plausible links.
"""


def parse_group(payload, context):
    if not isinstance(payload, dict) or set(payload) != {"dependencies", "durations", "resources"}:
        raise ValueError("expected exactly the keys dependencies, durations, resources")
    edges = parse_dependencies({"dependencies": payload["dependencies"]}, context)
    for e in edges:
        if e["predecessor"] not in context["group_ids"] or e["successor"] not in context["group_ids"]:
            raise ValueError(f"dependency {e['predecessor']}->{e['successor']} leaves the group; only in-group links are allowed here")
    seen = set()
    for e in edges:
        key = (e["predecessor"], e["successor"], e["type"])
        if key in seen:
            raise ValueError(f"duplicate typed dependency {list(key)}")
        seen.add(key)
    return {"dependencies": edges,
            "durations": parse_durations({"durations": payload["durations"]}, {"ids": context["group_ids"]}),
            "resources": parse_resources({"resources": payload["resources"]}, {"ids": context["group_ids"]})}


GROUP = AgentSpec("group", GROUP_PROMPT, parse_group)
LINK = AgentSpec("link", LINK_PROMPT, parse_dependencies)
