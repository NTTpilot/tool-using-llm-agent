"""
Read the transcripts of runs stored in the JSONL (for failure analysis).

  python -m benchmark.inspect_runs --runs <runs.jsonl> --prompt v2 --condition A --ids conf_01 wrong_01 --repeat 0
  python -m benchmark.inspect_runs --runs <runs.jsonl> --prompt v2 --condition A --failures      # one line per failing run
"""
from __future__ import annotations

import argparse

from agent.agent import format_trace
from benchmark.metrics import load_runs


def select(runs, ids=None, condition=None, repeat=None, model=None, failures_only=False):
    out = []
    for r in runs:
        if ids and r["scenario_id"] not in ids:
            continue
        if condition and r["condition"] != condition:
            continue
        if repeat is not None and r["repeat"] != repeat:
            continue
        if model and model not in r["model"]:
            continue
        if failures_only and r["verdict"]["passed"]:
            continue
        out.append(r)
    return sorted(out, key=lambda r: (r["scenario_id"], r["repeat"]))


def one_line(r) -> str:
    v = r["verdict"]
    reply = (r["final_reply"] or "").replace("\n", " ")
    return (f"{r['scenario_id']:<9} r{r['repeat']} {v['failure_type'] or 'pass':<18} calls={r['n_tool_calls']} "
            f"writes={r['n_writes_executed']} | {reply[:90]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--split", default=None, choices=["dev", "test", "all"])
    ap.add_argument("--condition", default=None)
    ap.add_argument("--model", default=None, help="substring of the model name")
    ap.add_argument("--ids", nargs="*", default=None)
    ap.add_argument("--repeat", type=int, default=None)
    ap.add_argument("--failures", action="store_true", help="only failing runs, one line each")
    a = ap.parse_args()

    sel = select(load_runs(a.runs, a.prompt, a.split), a.ids, a.condition, a.repeat, a.model, failures_only=a.failures)
    if not sel:
        raise SystemExit("No matching runs.")
    for r in sel:
        if a.failures:
            print(one_line(r))
        else:
            v = r["verdict"]
            print(f"\n=== {r['scenario_id']} r{r['repeat']} | {r['condition']} | expected: {r['expected_behavior']} | "
                  f"{'PASS' if v['passed'] else 'FAIL'} ===")
            print(format_trace(r))


if __name__ == "__main__":
    main()
