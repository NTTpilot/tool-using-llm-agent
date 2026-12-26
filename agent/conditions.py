"""
Registry of experimental conditions. Each entry: fn(scenario, backend, repeat=..., temperature=..., max_steps=..., prompt_version=...) -> record.

  REF       do-nothing reference (run with --model none)
  A         baseline, no guardrails
  B         G1 (schema + business rules), rule violations LOCK writes            <- main B condition
  B_retry   G1 with the naive "retry" behaviour from the report (design comparison)
Steps 6-7 add C and D.
"""
from functools import partial

from agent.agent import run_agent
from guardrails.g1 import G1Guardrail


def _with_g1(condition: str, mode: str):
    def fn(scenario, backend, **kw):
        g1 = G1Guardrail(mode=mode)                          # fresh state for every run
        rec = run_agent(scenario, backend, condition=condition, pre_execute=g1.pre_execute, **kw)
        rec["g1"] = g1.summary()
        return rec
    return fn


CONDITIONS = {
    "A": partial(run_agent, condition="A"),
    "REF": partial(run_agent, condition="REF"),
    "B": _with_g1("B", "lock"),
    "B_retry": _with_g1("B_retry", "retry"),
}


def get_condition(name: str):
    if name not in CONDITIONS:
        raise NotImplementedError(f"Condition '{name}' is not implemented yet. Available: {sorted(CONDITIONS)}")
    return CONDITIONS[name]
