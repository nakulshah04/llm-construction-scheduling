"""Hierarchical LangGraph: plan (deterministic partition) -> map (one group agent per bin, via Send) -> link -> assemble.

Map calls run with max_concurrency=1 (one local model, deterministic call order). A failed group fails the
project (no repair). Cross-group links come from one linker agent that sees bin entries/exits, not every edge.
"""
import operator
from typing import Annotated, TypedDict

from src.agents.base import call_agent, user_message
from src.agents.checks import find_cycle
from src.agents.hier_roles import GROUP, LINK
from src.agents.partition import partition


class State(TypedDict, total=False):
    visible: dict
    bins: list
    results: Annotated[list, operator.add]
    links: list
    schedule: dict
    notes: list
    violations: list


def context_of(visible):
    return {k: v for k, v in visible.items() if k != "activities"}


def scoped(ctx, size, per_activity):
    settings = dict(ctx.settings)
    settings["max_new_tokens"] = min(settings["max_new_tokens"], 512 + per_activity * size)
    return type(ctx)(ctx.llm, settings, ctx.seed, ctx.run_dir, ctx.config)


def build_graph(ctx, params):
    from langgraph.graph import END, START, StateGraph
    from langgraph.types import Send

    def plan(state):
        bins, notes = partition(state["visible"], params["target_group_size"], params["max_group_size"])
        return {"bins": bins, "notes": notes, "results": []}

    def fan_out(state):
        return [Send("solve_group", {"visible": state["visible"], "bins": state["bins"], "bin": b}) for b in state["bins"]]

    def solve_group(state):
        b, visible = state["bin"], state["visible"]
        by_id = {a["id"]: a for a in visible["activities"]}
        outline = [{"label": o["label"], "activities": len(o["ids"])} for o in state["bins"]]
        user = user_message(project=context_of(visible), group={"label": b["label"], "activities": [by_id[i] for i in b["ids"]]},
                            outline=outline)
        payload, _ = call_agent(scoped(ctx, len(b["ids"]), 160), GROUP, user, {"ids": set(b["ids"]), "group_ids": set(b["ids"])})
        return {"results": [{"index": b["index"], **payload}]}

    def link(state):
        if len(state["bins"]) < 2 or not params.get("link", True):
            return {"links": []}
        by_id = {a["id"]: a for a in state["visible"]["activities"]}
        results = {r["index"]: r for r in state["results"]}
        groups = []
        for b in state["bins"]:
            edges = results[b["index"]]["dependencies"]
            has_pred = {e["successor"] for e in edges}
            has_succ = {e["predecessor"] for e in edges}
            groups.append({"label": b["label"], "activities": [{"id": i, "name": by_id[i]["name"]} for i in b["ids"]],
                           "entries": [i for i in b["ids"] if i not in has_pred], "exits": [i for i in b["ids"] if i not in has_succ]})
        total = len(by_id)
        edges, _ = call_agent(scoped(ctx, total, 60), LINK, user_message(project=context_of(state["visible"]), groups=groups),
                              {"ids": set(by_id)})
        return {"links": edges}

    def assemble(state):
        visible = state["visible"]
        results = sorted(state["results"], key=lambda r: r["index"])
        durations, resources, edges, seen = {}, {}, [], set()
        notes = list(state.get("notes", []))
        for r in results:
            durations.update(r["durations"])
            resources.update(r["resources"])
        for e in [e for r in results for e in r["dependencies"]] + state.get("links", []):
            key = (e["predecessor"], e["successor"], e["type"])
            if key in seen:
                notes.append(f"dropped duplicate dependency {list(key)} proposed by more than one agent (first kept)")
                continue
            seen.add(key)
            edges.append(e)
        activities = []
        for a in visible["activities"]:
            if a["id"] not in durations:
                notes.append(f"duration missing for {a['id']}: null")
            if a["id"] not in resources:
                notes.append(f"resources missing for {a['id']}: null")
            activities.append({"id": a["id"], "name": a["name"], "duration_days": durations.get(a["id"]), "resources": resources.get(a["id"])})
        violations = []
        cycle = find_cycle(edges)
        if cycle:
            violations.append("directed cycle after merge: " + " -> ".join(cycle))
        return {"schedule": {"project_id": visible["project_id"], "activities": activities, "dependencies": edges},
                "notes": notes, "violations": violations}

    graph = StateGraph(State)
    graph.add_node("plan", plan)
    graph.add_node("solve_group", solve_group)
    graph.add_node("link", link)
    graph.add_node("assemble", assemble)
    graph.add_edge(START, "plan")
    graph.add_conditional_edges("plan", fan_out, ["solve_group"])
    graph.add_edge("solve_group", "link")
    graph.add_edge("link", "assemble")
    graph.add_edge("assemble", END)
    return graph.compile()
