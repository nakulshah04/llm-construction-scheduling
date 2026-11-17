"""Sequential role pipeline as a LangGraph: dependency -> duration -> resource -> assemble.

SOP-style hand-off (as in MetaGPT): each specialist sees the project plus the previous agents' accepted
output. No revision loop: an invalid agent output fails the project (same no-repair policy as the baseline).
"""
from typing import TypedDict

from src.agents.base import call_agent, user_message
from src.agents.roles import DEPENDENCY, DURATION, RESOURCE, assemble, compact_edges


class State(TypedDict, total=False):
    visible: dict
    dependencies: list
    durations: dict
    resources: dict
    schedule: dict
    notes: list


def build_graph(ctx, dedupe=False):
    from langgraph.graph import END, START, StateGraph

    def ids(state):
        return {"ids": {a["id"] for a in state["visible"]["activities"]}}

    def dependency_node(state):
        edges, _ = call_agent(ctx, DEPENDENCY, user_message(project=state["visible"]), ids(state))
        return {"dependencies": edges}

    def duration_node(state):
        durations, _ = call_agent(ctx, DURATION, user_message(project=state["visible"], dependencies=compact_edges(state["dependencies"])), ids(state))
        return {"durations": durations}

    def resource_node(state):
        resources, _ = call_agent(ctx, RESOURCE, user_message(project=state["visible"], dependencies=compact_edges(state["dependencies"]),
                                  durations=state["durations"]), ids(state))
        return {"resources": resources}

    def assemble_node(state):
        schedule, notes = assemble(state["visible"], state["dependencies"], state["durations"], state["resources"], dedupe)
        return {"schedule": schedule, "notes": notes}

    graph = StateGraph(State)
    for name, fn in (("dependency", dependency_node), ("duration", duration_node),
                     ("resource", resource_node), ("assemble", assemble_node)):
        graph.add_node(name, fn)
    graph.add_edge(START, "dependency")
    graph.add_edge("dependency", "duration")
    graph.add_edge("duration", "resource")
    graph.add_edge("resource", "assemble")
    graph.add_edge("assemble", END)
    return graph.compile()
