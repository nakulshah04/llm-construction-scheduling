"""Validate -> repair loop (LLM-Modulo style: an external verifier critiques, the LLM proposes a patch).

The repair agent sees ONLY the violations and the activities/edges they involve, and answers with a small patch
(remove/add dependencies, set durations/resources). The patch is applied deterministically and re-validated.
detect mode records violations without any LLM call; repair mode loops up to `max_rounds`.
"""
import copy
import math
from typing import TypedDict

from src.agents.base import AgentSpec, call_agent_lenient, user_message
from src.agents.roles import COMMON, compact_edges, parse_resources
from src.generation.schema import RELATION_TYPES, validate_schedule
from src.validation.checks import HARD_KINDS, validate
from src.validation.feedback import feedback_items, summary

REPAIR_PROMPT = "ROLE: repair\n" + COMMON + """
A verifier found constraint violations in the schedule below. Return ONLY a patch that fixes the listed violations;
do not touch anything else. Input: project context, "violations" (kind, message, activity_ids), "focus_activities"
(id, name, duration, resources of the involved activities), "focus_dependencies" (strings "predecessor>successor TYPE lag"
for links touching them) and the resource_pool. Return exactly:
{"remove_dependencies": [{"predecessor": "ID", "successor": "ID", "type": "FS"}],
 "add_dependencies": [{"predecessor": "ID", "successor": "ID", "type": "FS", "lag_days": 0.0}],
 "set_durations": [{"id": "ID", "duration_days": 1.0}],
 "set_resources": [{"id": "ID", "resources": [{"name": "label", "qty": 1.0}]}]}
All four keys are required (use [] when empty). To break a cycle remove the link that is least defensible
physically (check direction: for FS the predecessor must finish before the successor starts), or retype it by removing
and adding it. For capacity violations lower the quantity or choose resources from the pool. Do not invent new
activities, durations or resources unrelated to the violations.
"""


def parse_patch(payload, context):
    keys = {"remove_dependencies", "add_dependencies", "set_durations", "set_resources"}
    if not isinstance(payload, dict) or set(payload) != keys or any(not isinstance(payload[k], list) for k in keys):
        raise ValueError("expected exactly the four patch lists")
    ids = context["ids"]
    for e in payload["remove_dependencies"]:
        if not isinstance(e, dict) or set(e) != {"predecessor", "successor", "type"}:
            raise ValueError("remove_dependencies rows need predecessor, successor, type")
    for e in payload["add_dependencies"]:
        if not isinstance(e, dict) or set(e) != {"predecessor", "successor", "type", "lag_days"}:
            raise ValueError("add_dependencies rows need predecessor, successor, type, lag_days")
        if e["predecessor"] not in ids or e["successor"] not in ids or e["type"] not in RELATION_TYPES:
            raise ValueError(f"invalid added dependency {e}")
        if isinstance(e["lag_days"], bool) or not isinstance(e["lag_days"], (int, float)) or not math.isfinite(e["lag_days"]):
            raise ValueError("lag_days must be a finite number")
    for r in payload["set_durations"]:
        if not isinstance(r, dict) or set(r) != {"id", "duration_days"} or r["id"] not in ids:
            raise ValueError("set_durations rows need a known id and duration_days")
        d = r["duration_days"]
        if d is not None and (isinstance(d, bool) or not isinstance(d, (int, float)) or not math.isfinite(d) or d < 0):
            raise ValueError("duration_days must be a nonnegative number or null")
    parse_resources({"resources": payload["set_resources"]}, context)
    return payload


REPAIR = AgentSpec("repair", REPAIR_PROMPT, parse_patch)


def apply_patch(schedule, patch):
    """Deterministic patch application. Returns (new_schedule, notes); never silently ignores a bad operation."""
    new, notes = copy.deepcopy(schedule), []
    existing = {(e["predecessor"], e["successor"], e["type"]) for e in new["dependencies"]}
    for e in patch["remove_dependencies"]:
        key = (e["predecessor"], e["successor"], e["type"])
        if key in existing:
            new["dependencies"] = [d for d in new["dependencies"] if (d["predecessor"], d["successor"], d["type"]) != key]
            existing.discard(key)
            notes.append(f"repair removed dependency {list(key)}")
        else:
            notes.append(f"repair asked to remove missing dependency {list(key)}: ignored")
    for e in patch["add_dependencies"]:
        key = (e["predecessor"], e["successor"], e["type"])
        if key in existing:
            notes.append(f"repair asked to add existing dependency {list(key)}: ignored")
            continue
        new["dependencies"].append(dict(e))
        existing.add(key)
        notes.append(f"repair added dependency {list(key)}")
    by_id = {a["id"]: a for a in new["activities"]}
    for r in patch["set_durations"]:
        by_id[r["id"]]["duration_days"] = r["duration_days"]
        notes.append(f"repair set duration of {r['id']} to {r['duration_days']}")
    for r in patch["set_resources"]:
        by_id[r["id"]]["resources"] = r["resources"]
        notes.append(f"repair set resources of {r['id']}")
    return validate_schedule(new, schedule["project_id"]), notes


def focus(schedule, visible, violations):
    ids = {i for v in violations for i in v["ids"]}
    for v in violations:           # a cycle/lag problem is fixed at its edges: include their endpoints
        ids |= {e for e in v["ids"]}
    edges = [e for e in schedule["dependencies"] if e["predecessor"] in ids or e["successor"] in ids]
    ids |= {e["predecessor"] for e in edges} | {e["successor"] for e in edges}
    acts = [{"id": a["id"], "name": a["name"], "duration_days": a["duration_days"], "resources": a["resources"]}
            for a in schedule["activities"] if a["id"] in ids]
    return acts[:80], compact_edges(edges)[:200]


class State(TypedDict, total=False):
    schedule: dict
    visible: dict
    violations: list
    timing: dict
    rounds: int
    log: list
    notes: list
    halt: bool


def build_graph(ctx, params):
    from langgraph.graph import END, START, StateGraph
    kinds = set(params["repair_kinds"])

    def check(state):
        result = validate(state["schedule"], state["visible"])
        log = list(state.get("log", []))
        log.append({"round": state.get("rounds", 0), **summary(result["violations"]), "violations": result["violations"]})
        return {"violations": result["violations"], "timing": result["timing"], "log": log}

    def route(state):
        todo = [v for v in state["violations"] if v["kind"] in kinds]
        if params["mode"] == "repair" and todo and state.get("rounds", 0) < params["max_rounds"] and not state.get("halt"):
            return "repair"
        return "done"

    def repair(state):
        todo = [v for v in state["violations"] if v["kind"] in kinds]
        acts, edges = focus(state["schedule"], state["visible"], todo)
        user = user_message(project={k: v for k, v in state["visible"].items() if k != "activities"},
                            violations=feedback_items(todo, kinds), focus_activities=acts, focus_dependencies=edges)
        ids = {"ids": {a["id"] for a in state["schedule"]["activities"]}}
        patch, raw, error = call_agent_lenient(ctx, REPAIR, user, ids, role="repair")
        notes = list(state.get("notes", []))
        if patch is None:
            notes.append(f"repair round {state.get('rounds', 0) + 1} produced an invalid patch ({error}); stopped")
            return {"halt": True, "rounds": state.get("rounds", 0) + 1, "notes": notes}
        try:
            schedule, applied = apply_patch(state["schedule"], patch)
        except ValueError as problem:
            notes.append(f"repair round {state.get('rounds', 0) + 1} patch rejected ({problem}); stopped")
            return {"halt": True, "rounds": state.get("rounds", 0) + 1, "notes": notes}
        return {"schedule": schedule, "rounds": state.get("rounds", 0) + 1, "notes": notes + applied}

    graph = StateGraph(State)
    graph.add_node("check", check)
    graph.add_node("repair", repair)
    graph.add_edge(START, "check")
    graph.add_conditional_edges("check", route, {"repair": "repair", "done": END})
    graph.add_edge("repair", "check")
    return graph.compile()


DEFAULTS = {"mode": "repair", "max_rounds": 2, "repair_kinds": sorted(HARD_KINDS), "format_retries": 2, "cpsat": False, "cpsat_time_limit": 10.0}
