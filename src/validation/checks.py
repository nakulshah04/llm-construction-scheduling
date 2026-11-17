"""Hard/soft constraint checks on a generated schedule (config e).

Violation = {"kind", "hard", "message", "ids"}.
  hard: self_loop, cycle, temporal_infeasible (positive cycle from lags), demand_exceeds_capacity
  soft: missing_durations, unknown_resource, peak_over_capacity (earliest-start profile needs leveling)
Resource capacity can only be checked where the project supplies a resource_pool with numeric availability
(9 of 23 validation projects) and the schedule uses those resource names with quantities.
Why demand_exceeds_capacity is hard but peak_over_capacity is not: with no deadline a capacity-feasible schedule
exists unless one activity alone needs more than is available; exceeding capacity at earliest start only means
the work must be delayed (leveled), which a resource-constrained solver (src/validation/cpsat.py) quantifies.
"""
import re

from src.agents.checks import find_cycle
from src.evaluation.temporal import earliest_schedule

HARD_KINDS = {"self_loop", "cycle", "temporal_infeasible", "demand_exceeds_capacity"}


def violation(kind, message, ids=()):
    return {"kind": kind, "hard": kind in HARD_KINDS, "message": message, "ids": list(ids)}


def capacity_of(availability):
    """Leading number of messy availability values: 1, '1 ', '6 people', '4 #4'. None when unparseable."""
    if isinstance(availability, (int, float)) and not isinstance(availability, bool):
        return float(availability)
    match = re.match(r"\s*(\d+(?:\.\d+)?)", str(availability or ""))
    return float(match.group(1)) if match else None


def capacities(visible):
    return {r["name"]: capacity_of(r.get("availability")) for r in (visible or {}).get("resource_pool", [])
            if capacity_of(r.get("availability")) is not None}


def usage(schedule):
    """[(activity_id, resource_name, qty)] for resources with a known quantity."""
    return [(a["id"], r["name"], r["qty"]) for a in schedule["activities"] for r in (a["resources"] or [])
            if isinstance(r, dict) and r.get("qty") is not None]


def peak_profile(schedule, starts, name):
    events = []
    for a in schedule["activities"]:
        for r in a["resources"] or []:
            if isinstance(r, dict) and r["name"] == name and r.get("qty") and a["duration_days"]:
                events += [(starts[a["id"]], r["qty"]), (starts[a["id"]] + a["duration_days"], -r["qty"])]
    level = peak = 0.0
    for _, delta in sorted(events, key=lambda e: (e[0], e[1])):   # releases before acquisitions at equal times
        level += delta
        peak = max(peak, level)
    return peak


def validate(schedule, visible=None):
    found = []
    edges = schedule["dependencies"]
    loops = [e["predecessor"] for e in edges if e["predecessor"] == e["successor"]]
    if loops:
        found.append(violation("self_loop", f"activity {loops[0]} depends on itself", loops))
    cycle = find_cycle([e for e in edges if e["predecessor"] != e["successor"]])
    if cycle:
        found.append(violation("cycle", "directed cycle " + " -> ".join(cycle) + "; remove or retype at least one of these links", cycle[:-1]))
    timing = earliest_schedule(schedule)
    if timing["status"] == "infeasible_positive_cycle":
        found.append(violation("temporal_infeasible", "the links form a loop of positive length, so no start times satisfy all of them (durations/lags around the loop add up to more than zero)", cycle[:-1] if cycle else ()))
    if timing["status"] == "missing_durations":
        missing = [a["id"] for a in schedule["activities"] if a["duration_days"] is None]
        found.append(violation("missing_durations", f"{len(missing)} activities have no duration (null), so temporal feasibility cannot be assessed", missing[:30]))
    cap = capacities(visible)
    if cap:
        known = {r["name"] for r in visible.get("resource_pool", [])}
        unknown = sorted({(a["id"], r["name"]) for a in schedule["activities"] for r in (a["resources"] or [])
                          if isinstance(r, dict) and r["name"] not in known})
        if unknown:
            found.append(violation("unknown_resource", f"resources not in the supplied pool: {sorted({n for _, n in unknown})[:10]}", [a for a, _ in unknown][:30]))
        for activity_id, name, qty in usage(schedule):
            if name in cap and qty > cap[name] + 1e-9:
                found.append(violation("demand_exceeds_capacity", f"activity {activity_id} needs {qty:g} of '{name}' but only {cap[name]:g} exist", [activity_id]))
        if timing["status"] == "ok":
            for name in cap:
                peak = peak_profile(schedule, timing["earliest_start_days"], name)
                if peak > cap[name] + 1e-9:
                    found.append(violation("peak_over_capacity", f"'{name}' peaks at {peak:g} against {cap[name]:g} when every activity starts as early as possible (leveling needed)"))
    return {"violations": found, "timing": {k: timing.get(k) for k in ("status", "makespan_days")}}
