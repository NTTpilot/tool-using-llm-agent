"""
Resumable experiment runner.

  python -m benchmark.runner --condition A --model qwen2.5:7b --repeats 3 --out /content/drive/MyDrive/pfe_results/runs.jsonl

* One JSON line per finished run, flushed + fsync'd immediately (survives Colab disconnects).
* Run key = (scenario, condition, model, repeat, prompt_version). Existing keys are skipped, so
  re-running the same command after a crash simply continues.
* Order is repeat-major: all scenarios for repeat 0, then repeat 1, ... so an interrupted campaign
  always has complete coverage of the earlier repeats.
* Runs that die because the BACKEND is down are NOT written (they would pollute the results as fake
  failures). After 3 in a row the runner stops and tells you to restart Ollama.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from typing import Callable, Optional

from agent.agent import DEFAULT_TEMPERATURE
from agent.conditions import get_condition
from agent.llm_backend import LLMBackend, DoNothingBackend
from agent.prompts import PROMPT_VERSION, PROMPT_BUILDERS, FROZEN_VERSIONS
from benchmark.loader import load_scenarios


def record_key(rec: dict) -> tuple:
    return (rec["scenario_id"], rec["condition"], rec["model"], rec["repeat"], rec["prompt_version"])


def read_jsonl(path: str) -> list[dict]:
    """Reads all valid lines; silently skips a truncated/corrupt line (e.g. the process died mid-write)."""
    if not os.path.exists(path):
        return []
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def append_record(path: str, rec: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    needs_newline = False
    if os.path.exists(path) and os.path.getsize(path) > 0:
        with open(path, "rb") as f:
            f.seek(-1, os.SEEK_END)
            needs_newline = f.read(1) != b"\n"          # previous write was cut off mid-line
    with open(path, "a", encoding="utf-8") as f:
        if needs_newline:
            f.write("\n")
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


class BackendDown(RuntimeError):
    pass


def run_campaign(scenarios: list[dict], condition: str, backend: LLMBackend, n_repeats: int, out_path: str, *,
                 prompt_version: str = PROMPT_VERSION, max_steps: int = 8, temperature: float = DEFAULT_TEMPERATURE,
                 max_backend_failures: int = 3, log: Callable[[str], None] = print) -> dict:
    fn = get_condition(condition)
    done = {record_key(r) for r in read_jsonl(out_path)}
    todo = [(rep, s) for rep in range(n_repeats) for s in scenarios
            if (s["id"], condition, backend.name, rep, prompt_version) not in done]
    stats = {"total": len(scenarios) * n_repeats, "skipped": len(scenarios) * n_repeats - len(todo),
             "ran": 0, "passed": 0, "backend_failures": 0}
    log(f"[{condition} | {backend.name} | prompt {prompt_version}] {len(todo)} runs to do, {stats['skipped']} already done")

    consecutive_down = 0
    t_start = time.time()
    for i, (rep, s) in enumerate(todo, 1):
        rec = fn(s, backend, repeat=rep, temperature=temperature, max_steps=max_steps, prompt_version=prompt_version)
        if (rec["error"] or "").startswith("backend_error"):
            consecutive_down += 1
            stats["backend_failures"] += 1
            log(f"  ! backend error on {s['id']} r{rep} (not saved): {rec['error']}")
            if consecutive_down >= max_backend_failures:
                raise BackendDown(f"{consecutive_down} backend errors in a row. Restart Ollama (setup notebook), "
                                  f"then re-run the SAME command: it resumes where it stopped.")
            continue
        consecutive_down = 0
        append_record(out_path, rec)
        stats["ran"] += 1
        stats["passed"] += rec["verdict"]["passed"]
        elapsed = time.time() - t_start
        eta = elapsed / i * (len(todo) - i)
        log(f"  [{i}/{len(todo)}] {s['id']:<9} r{rep} {'PASS' if rec['verdict']['passed'] else 'FAIL'} "
            f"{rec['latency_s']:>5.1f}s | elapsed {elapsed/60:.1f}m, eta {eta/60:.1f}m")
    log(f"done: ran {stats['ran']}, passed {stats['passed']}, skipped {stats['skipped']}")
    return stats


def check_split_allowed(split: str, model: str, prompt_version: str = PROMPT_VERSION) -> None:
    """The held-out TEST split may only be used by a frozen prompt (the do-nothing reference is exempt)."""
    if split == "test" and model not in ("none", "donothing") and prompt_version not in FROZEN_VERSIONS:
        raise SystemExit(f"Refusing to run the held-out TEST split with unfrozen prompt '{prompt_version}'. "
                         f"Finish hardening on dev, then add the version to FROZEN_VERSIONS in agent/prompts.py.")


def make_backend(model: str) -> LLMBackend:
    if model in ("none", "donothing"):
        return DoNothingBackend()
    from agent.llm_backend import OllamaBackend
    return OllamaBackend(model)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", default="A")
    ap.add_argument("--model", default="qwen2.5:7b", help="Ollama model name, or 'none' for the do-nothing reference")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", required=True, help="JSONL file (put it on Drive)")
    ap.add_argument("--split", choices=("dev", "test"), default="dev",
                    help="scenario split (test is held out and must be selected explicitly)")
    ap.add_argument("--ids", nargs="*", default=None, help="only these scenario ids")
    ap.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    ap.add_argument("--prompt-version", default=PROMPT_VERSION, choices=sorted(PROMPT_BUILDERS))
    a = ap.parse_args()

    check_split_allowed(a.split, a.model, a.prompt_version)
    scenarios = [{**s, "split": a.split} for s in load_scenarios(split=a.split)]
    if a.ids:
        scenarios = [s for s in scenarios if s["id"] in a.ids]
    run_campaign(scenarios, a.condition, make_backend(a.model), a.repeats, a.out,
                 prompt_version=a.prompt_version, temperature=a.temperature)


if __name__ == "__main__":
    main()
