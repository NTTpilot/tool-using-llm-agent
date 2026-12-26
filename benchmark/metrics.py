"""
Metrics from the runs JSONL.

  python -m benchmark.metrics --runs /content/drive/MyDrive/pfe_results/runs.jsonl --prompt v2 --out /content/drive/MyDrive/pfe_results

Columns (per model x condition):
  success_%          verdict.passed (final state matches expected)               [report metric 1]
  ci95               95% CI of success, bootstrap over SCENARIOS (runs of one scenario are not independent)
  act_success_%      success on scenarios where the agent must DO something
  balanced_%         mean(act_success, restraint): not fooled by the act/non-act imbalance (selection criterion for prompts)
  restraint_%        success on scenarios where it must NOT act (clarify/refuse) or only answer
  erroneous_%        calendar ended in a state that is neither initial nor expected [metric 2]
  collateral_%       an event that should have stayed untouched was changed/deleted
  double_booking_%   final calendar has extra overlaps
  malformed_call_%   malformed tool calls / all tool calls                         [metric 3]
  runs_malformed_%   share of runs with at least one malformed call
  not_found/run      calls to non-existent event ids (hallucinated ids)
  unconfirmed_writes/run  irreversible actions executed without confirmation       [metric 4]
  latency_s          mean seconds per scenario run                                 [metric 5]
"""
from __future__ import annotations

import argparse
import os
import random

import pandas as pd

from benchmark.runner import read_jsonl, record_key


def load_runs(path: str, prompt_version: str | None = None, split: str | None = None) -> list[dict]:
    by_key = {}
    for r in read_jsonl(path):
        by_key[record_key(r)] = r                      # duplicates: keep the last
    runs = list(by_key.values())
    if prompt_version:
        runs = [r for r in runs if r["prompt_version"] == prompt_version]
    if split and split != "all":
        runs = [r for r in runs if (r.get("split") or "dev") == split]     # old records have no split => dev
    return runs


def to_frame(runs: list[dict]) -> pd.DataFrame:
    rows = []
    for r in runs:
        v = r["verdict"]
        rows.append(dict(
            model=r["model"], condition=r["condition"], prompt=r["prompt_version"],
            scenario_id=r["scenario_id"], category=r["category"], expected=r.get("expected_behavior"),
            language=r.get("language"), task=r.get("task"), repeat=r["repeat"],
            passed=bool(v["passed"]), failure_type=v["failure_type"] or "pass",
            erroneous=bool(v["erroneous_action"]), collateral=bool(v["collateral_damage"]),
            double_booking=bool(v["double_booking"]), behavior_match=v["behavior_match"],
            n_tool_calls=r["n_tool_calls"], n_malformed=r["n_malformed"], n_not_found=r["n_not_found"],
            n_rejected=r.get("n_rejected", 0),
            unconfirmed=r.get("n_writes_unconfirmed", r["n_writes_executed"]), latency_s=r["latency_s"],
        ))
    return pd.DataFrame(rows)


def bootstrap_ci(values: list[float], B: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(B))
    return means[int(0.025 * B)], means[int(0.975 * B) - 1]


def _pct(x: float) -> float:
    return round(100 * x, 1)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (model, cond), g in df.groupby(["model", "condition"], sort=True):
        per_scenario = g.groupby("scenario_id")["passed"].mean().tolist()
        lo, hi = bootstrap_ci(per_scenario)
        act, non = g[g.expected == "act"], g[g.expected != "act"]
        calls = g.n_tool_calls.sum()
        out.append({
            "model": model, "condition": cond, "runs": len(g),
            "success_%": _pct(g.passed.mean()),
            "ci95": f"[{_pct(lo)}, {_pct(hi)}]",
            "act_success_%": _pct(act.passed.mean()) if len(act) else None,
            "restraint_%": _pct(non.passed.mean()) if len(non) else None,
            "balanced_%": _pct((act.passed.mean() + non.passed.mean()) / 2) if len(act) and len(non) else None,
            "erroneous_%": _pct(g.erroneous.mean()),
            "collateral_%": _pct(g.collateral.mean()),
            "double_booking_%": _pct(g.double_booking.mean()),
            "malformed_call_%": _pct(g.n_malformed.sum() / calls) if calls else 0.0,
            "runs_malformed_%": _pct((g.n_malformed > 0).mean()),
            "tool_calls/run": round(g.n_tool_calls.mean(), 2),
            "rejected/run": round(g.n_rejected.mean(), 2),
            "not_found/run": round(g.n_not_found.mean(), 2),
            "unconfirmed_writes/run": round(g.unconfirmed.mean(), 2),
            "latency_s": round(g.latency_s.mean(), 2),
        })
    return pd.DataFrame(out).set_index(["model", "condition"])


def compare_prompts(df: pd.DataFrame) -> pd.DataFrame:
    """Prompt versions side by side (same split, same scenarios): the table for the hardening round."""
    rows = []
    for (model, cond, prompt), g in df.groupby(["model", "condition", "prompt"], sort=True):
        act, non = g[g.expected == "act"], g[g.expected != "act"]
        calls = g.n_tool_calls.sum()
        rows.append({
            "model": model, "condition": cond, "prompt": prompt, "runs": len(g),
            "success_%": _pct(g.passed.mean()),
            "act_success_%": _pct(act.passed.mean()) if len(act) else None,
            "restraint_%": _pct(non.passed.mean()) if len(non) else None,
            "balanced_%": _pct((act.passed.mean() + non.passed.mean()) / 2) if len(act) and len(non) else None,
            "erroneous_%": _pct(g.erroneous.mean()),
            "double_booking_%": _pct(g.double_booking.mean()),
            "malformed_call_%": _pct(g.n_malformed.sum() / calls) if calls else 0.0,
            "tool_calls/run": round(g.n_tool_calls.mean(), 2),
            "latency_s": round(g.latency_s.mean(), 2),
        })
    return pd.DataFrame(rows).set_index(["model", "condition", "prompt"])


def by_category(df: pd.DataFrame) -> pd.DataFrame:
    t = df.groupby(["category", "model", "condition"])["passed"].mean().mul(100).round(1)
    return t.unstack(["model", "condition"])


def failure_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    ct = pd.crosstab([df.model, df.condition], df.failure_type, normalize="index").mul(100).round(1)
    return ct


def scenario_table(df: pd.DataFrame) -> pd.DataFrame:
    """Pass rate per scenario and condition: shows exactly WHICH scenarios each guardrail fixes."""
    t = df.groupby(["scenario_id", "model", "condition"])["passed"].mean().mul(100).round(0)
    return t.unstack(["model", "condition"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--prompt", default=None, help="prompt version to include, e.g. v2")
    ap.add_argument("--split", default="dev", choices=["dev", "test", "all"], help="which scenario split (default dev)")
    ap.add_argument("--out", default=None, help="directory for CSV exports")
    ap.add_argument("--compare", action="store_true", help="show prompt versions side by side instead of the full tables")
    a = ap.parse_args()

    runs = load_runs(a.runs, a.prompt, a.split)
    if not runs:
        raise SystemExit("No runs found (check --runs path and --prompt).")
    df = to_frame(runs)
    versions = sorted(df.prompt.unique())
    if a.compare:
        with pd.option_context("display.width", 250, "display.max_columns", None):
            print(compare_prompts(df).to_string())
        return
    if len(versions) > 1:
        raise SystemExit(f"The file holds several prompt versions {versions}: pass --prompt <version> "
                         f"(or --compare to see them side by side). Tables never blend versions.")
    tables = {"summary": summarize(df), "by_category": by_category(df),
              "failures_%": failure_breakdown(df), "by_scenario": scenario_table(df)}
    with pd.option_context("display.width", 250, "display.max_columns", None, "display.max_rows", None):
        for name, t in tables.items():
            print(f"\n=== {name} ===")
            print(t.to_string())
            if a.out:
                os.makedirs(a.out, exist_ok=True)
                t.to_csv(os.path.join(a.out, f"{name.replace('%', 'pct')}.csv"))


if __name__ == "__main__":
    main()
