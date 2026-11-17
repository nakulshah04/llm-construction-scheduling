"""Violations -> concise structured feedback for the repair agent."""


def feedback_items(violations, kinds):
    return [{"kind": v["kind"], "message": v["message"], "activity_ids": v["ids"][:30]} for v in violations if v["kind"] in kinds]


def summary(violations):
    return {"hard": sum(v["hard"] for v in violations), "soft": sum(not v["hard"] for v in violations),
            "kinds": sorted({v["kind"] for v in violations})}
