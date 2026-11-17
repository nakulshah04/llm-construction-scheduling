"""Orchestrator-worker LangGraph with targeted revision rounds.

draft: dependency, duration, resource workers answer once (invalid answers are kept as errors)
orchestrate: programmatic checks produce per-worker issues
  hard issues (must be fixed): unparseable output, duplicate typed edges, directed cycles
  soft issues (accepted with a note if unfixed): empty/mostly isolated graph, missing duration/resource rows
revise: only workers with issues are re-called, shown their previous output plus the exact issues
Loop until no issues or `max_rounds` revision rounds; unresolved hard issues fail the project (no silent repair).
"""
from typing import TypedDict

from src.agents import checks
from src.agents.base import AgentSpec, call_agent_lenient, user_message
from src.agents.roles import DEPENDENCY, DURATION, RESOURCE, assemble, compact_edges

ROLES = ("dependency", "duration", "resource")
REVISION_NOTE = """

Revision requests: if the input contains "revision_request", the orchestrator rejected your previous output
(shown as "previous_output"; dependencies appear as "predecessor>successor TYPE lag" strings) for the listed issues. Fix exactly those issues, keep everything that was not
criticized, and return the complete corrected JSON object in the same schema."""
SPECS = {r: AgentSpec(s.role, s.system_prompt + REVISION_NOTE, s.parse)
         for r, s in zip(ROLES, (DEPENDENCY, DURATION, RESOURCE))}
HARD = {"parse_error", "duplicate_edge", "cycle"}


class State(TypedDict, total=False):
    visible: dict
    outputs: dict      # role -> parsed payload or None
    raws: dict
    errors: dict       # role -> parse error string
    issues: dict       # role -> [{"kind", "hard", "message"}]
    round: int
    history: list
    schedule: dict
    notes: list


def collect_issues(visible, outputs, errors, params):
    ids = [a["id"] for a in visible["activities"]]
    issues = {}
    for role in ROLES:
        found = []
        if errors.get(role):
            found.append({"kind": "parse_error", "hard": True, "message": errors[role]})
        elif role == "dependency":
            edges = outputs["dependency"]
            for key in checks.duplicate_edges(edges):
                found.append({"kind": "duplicate_edge", "hard": True, "message": f"duplicate typed dependency {list(key)}; list each (predecessor, successor, type) once"})
            cycle = checks.find_cycle(edges)
            if cycle:
                found.append({"kind": "cycle", "hard": True, "message": "directed cycle " + " -> ".join(cycle) + "; break it by removing or retyping the wrong link"})
            if len(ids) >= params["min_activities_for_graph_check"]:
                if not edges:
                    found.append({"kind": "empty_graph", "hard": False, "message": f"no dependencies returned for {len(ids)} activities; consider the plausible prerequisite links"})
                else:
                    isolated = checks.isolated_activities(ids, edges)
                    if len(isolated) / len(ids) > params["isolated_threshold"]:
                        names = {a["id"]: a["name"] for a in visible["activities"]}
                        found.append({"kind": "isolated", "hard": False, "message": f"{len(isolated)} of {len(ids)} activities have no dependency at all, e.g. "
                                      + "; ".join(f"{i} ({names[i]})" for i in isolated[:15]) + "; consider whether they really have no prerequisites or successors"})
        else:
            missing = checks.missing_ids(ids, outputs[role])
            if missing:
                found.append({"kind": "missing_rows", "hard": False, "message": f"no row returned for activity IDs {missing[:30]}; return exactly one row per input activity (null if unknown)"})
        if found:
            issues[role] = found
    return issues


def build_graph(ctx, params):
    from langgraph.graph import END, START, StateGraph
    ids_of = lambda state: {"ids": {a["id"] for a in state["visible"]["activities"]}}

    def run_role(role, state, extra=None):
        previous = {r: state.get("outputs", {}).get(r) for r in ROLES}
        user = {"project": state["visible"]}
        if role != "dependency":
            user["dependencies"] = compact_edges(previous["dependency"] or [])
        if role == "resource":
            user["durations"] = previous["duration"]
        if extra:
            user["revision_request"] = extra
        label = role + ("_revision" if extra else "")
        return call_agent_lenient(ctx, SPECS[role], user_message(**user), ids_of(state), role=label)

    def draft(role):
        def node(state):
            payload, raw, error = run_role(role, state)
            return {"outputs": {**state.get("outputs", {}), role: payload}, "raws": {**state.get("raws", {}), role: raw},
                    "errors": {**state.get("errors", {}), role: error}}
        return node

    def orchestrate(state):
        issues = collect_issues(state["visible"], state["outputs"], state["errors"], params)
        history = list(state.get("history", []))
        history.append({"round": state.get("round", 0), "issues": {r: [i["kind"] for i in v] for r, v in issues.items()}})
        return {"issues": issues, "history": history}

    def route(state):
        return "revise" if state["issues"] and state.get("round", 0) < params["max_rounds"] else "assemble"

    def revise(state):
        outputs, raws, errors = dict(state["outputs"]), dict(state["raws"]), dict(state["errors"])
        for role in ROLES:                       # dependency first so later workers see the fixed graph
            if role in state["issues"]:
                previous = (compact_edges(outputs[role]) if role == "dependency" else outputs[role]) if outputs[role] is not None else raws[role][:3000]
                request = {"issues": [i["message"] for i in state["issues"][role]], "previous_output": previous}
                payload, raw, error = run_role(role, {**state, "outputs": outputs}, request)
                if payload is not None:
                    outputs[role], errors[role] = payload, None
                else:
                    errors[role] = error
                raws[role] = raw
        return {"outputs": outputs, "raws": raws, "errors": errors, "round": state.get("round", 0) + 1}

    def assemble_node(state):
        hard = [f"{r}: {i['message']}" for r, v in state["issues"].items() for i in v if i["hard"]]
        if hard:
            raise ValueError("Unresolved after revisions - " + " | ".join(hard))
        out = state["outputs"]
        schedule, notes = assemble(state["visible"], out["dependency"], out["duration"], out["resource"])
        soft = [f"{r}: {i['message']}" for r, v in state["issues"].items() for i in v]
        return {"schedule": schedule, "notes": notes + [f"unresolved soft issue - {m}" for m in soft]}

    graph = StateGraph(State)
    for role in ROLES:
        graph.add_node(role, draft(role))
    graph.add_node("orchestrate", orchestrate)
    graph.add_node("revise", revise)
    graph.add_node("assemble", assemble_node)
    graph.add_edge(START, "dependency")
    graph.add_edge("dependency", "duration")
    graph.add_edge("duration", "resource")
    graph.add_edge("resource", "orchestrate")
    graph.add_conditional_edges("orchestrate", route, {"revise": "revise", "assemble": "assemble"})
    graph.add_edge("revise", "orchestrate")
    graph.add_edge("assemble", END)
    return graph.compile()
