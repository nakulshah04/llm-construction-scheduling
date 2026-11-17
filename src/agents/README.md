# src/agents

Multi-agent building blocks. `roles.py` (dependency, duration, resource specialists) and `hier_roles.py` (group agent, linker)
hold prompts and parsers; `graphs/` has the LangGraph pipelines (`sequential`, `orchestrator`, `hierarchical`); `partition.py`
splits projects by WBS group; `evidence.py` adds per-agent retrieval to any pipeline; `checks.py` are the structural
checks the orchestrator uses; `fakes.py` are the offline stand-ins used by tests. Every system prompt starts with `ROLE: <name>`.
