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
