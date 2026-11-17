"""Offline stand-ins for the role agents, driven by the 'ROLE: x' first line of each system prompt."""
import json


def role_of(messages):
    first = messages[0]["content"].splitlines()[0]
    return first.split(":", 1)[1].strip() if first.startswith("ROLE:") else None


def project_of(messages):
    data = json.loads(messages[-1]["content"])
    return data.get("project", data)


def sequential_fake(messages):
    role, visible = role_of(messages), project_of(messages)
    acts = visible["activities"]
    if role == "dependency":
        return json.dumps({"dependencies": [{"predecessor": a["id"], "successor": b["id"], "type": "FS", "lag_days": 0.0}
                                            for a, b in zip(acts, acts[1:])]})
    if role == "duration":
        return json.dumps({"durations": [{"id": a["id"], "duration_days": 1.0} for a in acts]})
    if role == "resource":
        return json.dumps({"resources": [{"id": a["id"], "resources": None} for a in acts]})
    raise ValueError(f"No fake for role {role!r}")


def hierarchical_fake(messages):
    """group role: chain inside the group; link role: exit of each group -> entry of the next."""
    data = json.loads(messages[-1]["content"])
    role = role_of(messages)
    if role == "group":
        acts = data["group"]["activities"]
        return json.dumps({"dependencies": [{"predecessor": a["id"], "successor": b["id"], "type": "FS", "lag_days": 0.0}
                                            for a, b in zip(acts, acts[1:])],
                           "durations": [{"id": a["id"], "duration_days": 1.0} for a in acts],
                           "resources": [{"id": a["id"], "resources": None} for a in acts]})
    if role == "link":
        groups = data["groups"]
        return json.dumps({"dependencies": [{"predecessor": g["exits"][-1], "successor": n["entries"][0], "type": "FS", "lag_days": 0.0}
                                            for g, n in zip(groups, groups[1:]) if g["exits"] and n["entries"]]})
    raise ValueError(f"No fake for role {role!r}")


def repair_fake(messages):
    """Remove the closing edge of every reported cycle; otherwise an empty patch."""
    data = json.loads(messages[-1]["content"])
    removals = []
    for v in data["violations"]:
        if v["kind"] == "cycle" and len(v["activity_ids"]) > 1:
            ids = v["activity_ids"]
            removals.append({"predecessor": ids[-1], "successor": ids[0], "type": "FS"})
    return json.dumps({"remove_dependencies": removals, "add_dependencies": [], "set_durations": [], "set_resources": []})
