"""Optional OR-Tools CP-SAT formulation: resource-constrained project scheduling with generalized precedence.

Minimizes makespan subject to the schedule's precedence relations (FS/SS/FF/SF with lags) and cumulative resource
capacities. Used for (a) a resource-constrained makespan next to the precedence-only one and (b) proving a
schedule feasible. Import-guarded: the rest of the repo works without ortools.
"""
SCALE = 8          # days -> 1/8-day integers
QTY_SCALE = 10     # quantities/capacities -> tenths


def available():
    try:
        import ortools  # noqa: F401
        return True
    except ImportError:
        return False


def solve_rcpsp(durations, relations, demands, capacities, horizon=None, time_limit=10.0, workers=1):
    """durations: {id: int>=0}; relations: [(pred, succ, 'FS'|'SS'|'FF'|'SF', int lag)];
    demands: {id: {resource: int}}; capacities: {resource: int}. Returns (status, makespan|None)."""
    from ortools.sat.python import cp_model
    model = cp_model.CpModel()
    horizon = horizon or sum(durations.values()) + sum(max(0, r[3]) for r in relations) + 1
    start, end, interval = {}, {}, {}
    for i, d in durations.items():
        start[i] = model.NewIntVar(0, horizon, f"s{i}")
        end[i] = model.NewIntVar(0, horizon, f"e{i}")
        interval[i] = model.NewIntervalVar(start[i], d, end[i], f"i{i}")
    for p, s, kind, lag in relations:
        a, b = (end[p] if kind in ("FS", "FF") else start[p]), (start[s] if kind in ("FS", "SS") else end[s])
        model.Add(b >= a + lag)
    for name, cap in capacities.items():
        users = [(interval[i], q[name]) for i, q in demands.items() if q.get(name)]
        if users:
            model.AddCumulative([u[0] for u in users], [u[1] for u in users], cap)
    makespan = model.NewIntVar(0, horizon, "makespan")
    model.AddMaxEquality(makespan, list(end.values()))
    model.Minimize(makespan)
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.num_workers = workers
    status = solver.Solve(model)
    names = {cp_model.OPTIMAL: "optimal", cp_model.FEASIBLE: "feasible", cp_model.INFEASIBLE: "infeasible"}
    name = names.get(status, "unknown")
    return name, (solver.ObjectiveValue() if name in ("optimal", "feasible") else None)


def schedule_makespan(schedule, visible, time_limit=10.0):
    """Resource-constrained makespan in days for a schedule, or None when durations are missing/inputs unusable."""
    from src.validation.checks import capacities as pool_capacities, usage
    if any(a["duration_days"] is None for a in schedule["activities"]):
        return {"status": "missing_durations", "makespan_days": None}
    cap = {n: int(round(c * QTY_SCALE)) for n, c in pool_capacities(visible).items()}
    durations = {a["id"]: int(round(a["duration_days"] * SCALE)) for a in schedule["activities"]}
    demands = {}
    for activity_id, name, qty in usage(schedule):
        if name in cap:
            demands.setdefault(activity_id, {})[name] = demands.get(activity_id, {}).get(name, 0) + int(round(qty * QTY_SCALE))
    relations = [(e["predecessor"], e["successor"], e["type"], int(round(e["lag_days"] * SCALE))) for e in schedule["dependencies"]]
    status, value = solve_rcpsp(durations, relations, demands, cap, time_limit=time_limit)
    return {"status": status, "makespan_days": None if value is None else value / SCALE}
