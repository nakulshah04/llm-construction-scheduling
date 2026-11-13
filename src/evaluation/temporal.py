"""Precedence-only earliest starts for generalized relations, without resource leveling."""


def earliest_schedule(schedule):
    durations = {a['id']: a['duration_days'] for a in schedule['activities']}
    if not durations or any(v is None for v in durations.values()):
        return {'status': 'missing_durations', 'makespan_days': None}
    constraints = []
    for e in schedule['dependencies']:
        p, s, kind, lag = e['predecessor'], e['successor'], e['type'], e['lag_days']
        weight = lag + (durations[p] if kind in {'FS','FF'} else 0) - (durations[s] if kind in {'FF','SF'} else 0)
        constraints.append((p,s,kind,weight))
    starts = dict.fromkeys(durations, 0.0)
    for _ in range(len(starts)):
        changed = False
        for p,s,kind,weight in constraints:
            if starts[p]+weight > starts[s]+1e-9:
                starts[s] = starts[p]+weight
                changed = True
        if not changed:
            break
    else:
        return {'status': 'infeasible_positive_cycle', 'makespan_days': None}
    makespan = max(starts[k]+d for k,d in durations.items())
    latest = {k: makespan-d for k,d in durations.items()}
    for _ in range(len(starts)):
        changed = False
        for p,s,kind,weight in constraints:
            if latest[s]-weight < latest[p]-1e-9:
                latest[p] = latest[s]-weight
                changed = True
        if not changed:
            break
    critical = sorted(k for k in starts if abs(latest[k]-starts[k]) < 1e-7)
    return {'status': 'ok', 'makespan_days': makespan,
            'critical_activity_ids': critical, 'earliest_start_days': starts,
            'scope': 'precedence_only_no_resource_leveling'}
