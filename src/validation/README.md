# src/validation

`checks.py` validates a schedule (cycles, lag loops, resource capacity) and returns hard/soft violations; `repair.py` is the
validate-and-repair LangGraph (repair agent answers with a small patch, applied deterministically); `cpsat.py` is the optional
OR-Tools resource-constrained makespan model; `feedback.py` formats violations for the repair agent. The approach in
`src/experiments/approaches/validated.py` also re-asks the model once or twice when its answer does not parse.
