"""Draft Ghent adapter contract; confirm it against the team's actual JSON files."""

import math


RELATION_TYPES = {"FS", "SS", "FF", "SF"}


def nonempty_string(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a nonempty string")
    return value


def number(value, label, *, nullable=False, nonnegative=False):
    if nullable and value is None:
        return
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or (nonnegative and value < 0)):
        raise ValueError(f"{label} must be a finite {'nonnegative ' if nonnegative else ''}number")


def project_input(project):
    """Allowlist inputs so reference durations, edges and resources never enter prompts.

    Text fields must themselves be label-free; this cannot detect answers embedded
    inside an activity name. Raw dataset formats require an explicit adapter.
    """
    if not isinstance(project, dict):
        raise ValueError("Project must be an object")
    if 'template' in project or 'record_type' in project:
        from src.generation.ghent import input_record
        return input_record(project)
    project_id = nonempty_string(project.get("project_id"), "project_id")
    activities = project.get("activities")
    if not isinstance(activities, list) or not activities:
        raise ValueError("activities must be a nonempty list")
    visible, seen = [], set()
    for activity in activities:
        if not isinstance(activity, dict):
            raise ValueError("Each activity must be an object")
        activity_id = nonempty_string(activity.get("id"), "activity.id")
        if activity_id in seen:
            raise ValueError(f"Duplicate input activity ID: {activity_id}")
        seen.add(activity_id)
        row = {"id": activity_id,
               "name": nonempty_string(activity.get("name"), "activity.name")}
        if activity.get("wbs") is not None:
            row["wbs"] = nonempty_string(activity["wbs"], "activity.wbs")
        visible.append(row)
    return {"project_id": project_id, "activities": visible}


def validate_schedule(schedule, project_id=None):
    """Validate shape/IDs/units, without repairing model output or rejecting cycles."""
    if not isinstance(schedule, dict):
        raise ValueError("Schedule must be an object")
    if set(schedule) != {"project_id", "activities", "dependencies"}:
        raise ValueError("Schedule requires exactly project_id, activities, dependencies")
    nonempty_string(schedule["project_id"], "project_id")
    if project_id is not None and schedule["project_id"] != project_id:
        raise ValueError("Schedule project_id does not match the input project")
    if not isinstance(schedule["activities"], list):
        raise ValueError("activities must be a list")
    ids = set()
    for row in schedule["activities"]:
        if not isinstance(row, dict) or set(row) != {"id", "name", "duration_days", "resources"}:
            raise ValueError("Each activity requires id, name, duration_days, resources")
        activity_id = nonempty_string(row["id"], "activity.id")
        if activity_id in ids:
            raise ValueError(f"Duplicate output activity ID: {activity_id}")
        ids.add(activity_id)
        nonempty_string(row["name"], "activity.name")
        number(row["duration_days"], "duration_days", nullable=True, nonnegative=True)
        resources = row["resources"]
        if resources is not None:
            if not isinstance(resources, list):
                raise ValueError("resources must be a list of labels, or null if unknown")
            for resource in resources:
                if isinstance(resource, dict):
                    if set(resource) != {'name', 'qty'}:
                        raise ValueError('Resource objects require name and qty')
                    nonempty_string(resource['name'], 'resource name')
                    number(resource['qty'], 'resource quantity', nullable=True, nonnegative=True)
                else:
                    nonempty_string(resource, "resource label")
            names = [r['name'] if isinstance(r, dict) else r for r in resources]
            if len(names) != len(set(names)):
                raise ValueError("Duplicate resource label")
    if not isinstance(schedule["dependencies"], list):
        raise ValueError("dependencies must be a list")
    edges = set()
    for edge in schedule["dependencies"]:
        if not isinstance(edge, dict) or set(edge) != {"predecessor", "successor", "type", "lag_days"}:
            raise ValueError("Each dependency requires predecessor, successor, type, lag_days")
        for endpoint in ("predecessor", "successor"):
            if nonempty_string(edge[endpoint], endpoint) not in ids:
                raise ValueError(f"Unknown dependency endpoint: {edge[endpoint]}")
        if not isinstance(edge["type"], str) or edge["type"] not in RELATION_TYPES:
            raise ValueError("Dependency type must be FS, SS, FF or SF")
        number(edge["lag_days"], "lag_days")
        key = (edge["predecessor"], edge["successor"], edge["type"])
        if key in edges:
            raise ValueError("Duplicate typed dependency")
        edges.add(key)
    return schedule
