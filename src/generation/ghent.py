"""Explicit projections of collected-input records; source records stay unchanged."""

from copy import deepcopy


def normalize_record(record):
    """Normalize a copy; record every change and reject conflicting duplicates."""
    result = deepcopy(record)
    changes = []
    data = result['data']
    seen, rows = {}, []
    for row in data['activities']:
        key = row['id']
        if key in seen:
            if row != seen[key]:
                raise ValueError(f'Conflicting duplicate activity ID: {key}')
            changes.append({'kind': 'identical_activity_duplicate', 'id': key})
            continue
        seen[key] = deepcopy(row)
        if row.get('name') is None or (isinstance(row['name'], str) and not row['name'].strip()):
            row['name'] = f'[Unnamed activity {key}]'
            changes.append({'kind': 'missing_name_placeholder', 'id': key})
        rows.append(row)
    data['activities'] = rows
    seen, edges = {}, []
    for edge in data.get('relations', []) if record.get('record_type') == 'reference_schedule' else []:
        key = (edge['pred'], edge['succ'], edge['type'])
        if key in seen:
            if edge != seen[key]:
                raise ValueError(f'Conflicting duplicate dependency: {key}')
            changes.append({'kind': 'identical_dependency_duplicate', 'edge': list(key)})
            continue
        seen[key] = edge
        edges.append(edge)
    if 'relations' in data:
        data['relations'] = edges
    return result, changes


def fields(value, names):
    if not isinstance(value, dict):
        raise ValueError('Expected an object in the Ghent payload')
    selected = {key: deepcopy(value[key]) for key in names if key in value}
    if any(isinstance(v, (dict, list)) for v in selected.values()):
        raise ValueError('Expected scalar values in projected fields')
    return selected


def input_record(record):
    from src.generation.schema import project_input
    if (record.get('template') != 'collected-input/2'
            or record.get('record_type') != 'project_input'
            or record.get('access') not in {'model_input', 'model_input_masked'}
            or record.get('dataset') != 'ghent_dslib'
            or record.get('split') not in {'train', 'validation', 'test'}):
        raise ValueError('Expected a collected-input/2 Ghent model_input record with a fixed split')
    record, _ = normalize_record(record)
    data = record['data']
    groups = data.get('wbs_groups', [])
    group_ids = {g['id'] for g in groups}
    activities = []
    for row in data['activities']:
        activity = fields(row, ('id', 'name'))
        if row.get('group') is not None:
            if row['group'] not in group_ids:
                raise ValueError('Unknown WBS group')
            activity['wbs'] = row['group']
        activities.append(activity)
    result = project_input({'project_id': record['project_id'], 'activities': activities})
    result['project'] = fields(data.get('project', {}), ('name', 'sector', 'subtype', 'building', 'location'))
    result['calendar'] = fields(data.get('calendar', {}), ('hours_per_day', 'days_per_week'))
    result['wbs_groups'] = [fields(g, ('id', 'name', 'parent')) for g in groups]
    result['resource_pool'] = [fields(r, ('name', 'type', 'availability')) for r in data.get('resource_pool', [])]
    context = data.get('project_context', {})
    result['project_context'] = fields(context, ('scope_summary', 'storeys_reported', 'buildings_count',
        'floor_area_m2', 'structural_description', 'location'))
    # Each nested field is projected too: never copy arbitrary provenance/answer keys.
    for key in ('capacity', 'physical_extent'):
        result['project_context'][key] = [fields(item, ('value', 'unit', 'scope', 'qualifier'))
                                          for item in context.get(key, [])]
    for key in ('storeys_by_building', 'levels_in_scope', 'features'):
        values = context.get(key, [])
        if any(not isinstance(value, (str, int, float)) or isinstance(value, bool) for value in values):
            raise ValueError(f'Unexpected {key} value')
        result['project_context'][key] = deepcopy(values)
    return result


def reference_record(record):
    """Scoring-only projection preserving resource quantities and missing labels."""
    from src.generation.schema import validate_schedule
    if (record.get('record_type') != 'reference_schedule'
            or record.get('access') != 'scoring_only'
            or record.get('dataset') != 'ghent_dslib'):
        raise ValueError('Expected a Ghent scoring_only reference')
    record, _ = normalize_record(record)
    data = record['data']
    activities = []
    for row in data['activities']:
        resources = row.get('resources')
        activities.append({'id': row['id'], 'name': row['name'],
            'duration_days': row.get('duration_days'),
            'resources': None if resources is None else [fields(r, ('name', 'qty')) for r in resources]})
    return validate_schedule({'project_id': record['project_id'], 'activities': activities,
        'dependencies': [{'predecessor': r['pred'], 'successor': r['succ'],
                          'type': r['type'], 'lag_days': r['lag_days']} for r in data['relations']]})
