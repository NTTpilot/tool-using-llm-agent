"""
Registry of experimental conditions. Each entry: fn(scenario, backend, repeat=..., temperature=..., max_steps=...) -> record.
Steps 5-7 add B, C, D here. REF is the do-nothing reference (run it with --model none).
"""
from functools import partial

from agent.agent import run_agent

CONDITIONS = {
    "A": partial(run_agent, condition="A"),
    "REF": partial(run_agent, condition="REF"),
}


def get_condition(name: str):
    if name not in CONDITIONS:
        raise NotImplementedError(f"Condition '{name}' is not implemented yet. Available: {sorted(CONDITIONS)}")
    return CONDITIONS[name]
