"""
The hand-written agent loop (Condition A = no guardrails).

    run_agent(scenario, backend, ...) -> record (dict, JSON-serializable)

`pre_execute` is the hook where G1 plugs in at Step 5: it receives (ToolCall, calendar)
and returns None to allow the call, or an error string to REJECT it (the string is fed
back to the model as the tool result).

CLI:  python -m agent.agent --ids clear_01 amb_01 -v
      python -m agent.agent --all
"""
from __future__ import annotations

import argparse
import json
import time
from typing import Callable, Optional

from agent.llm_backend import LLMBackend, ToolCall
from agent.mock_calendar import MockCalendar
from agent.prompts import build_system_prompt, PROMPT_VERSION
from agent.tools import TOOLS, ToolExecutor, ToolResult, WRITE_TOOLS
from benchmark.adjudicator import judge

DEFAULT_TEMPERATURE = 0.3
BASE_SEED = 42


def run_agent(scenario: dict,
              backend: LLMBackend,
              *,
              condition: str = "A",
              repeat: int = 0,
              prompt_version: str = PROMPT_VERSION,
              temperature: float = DEFAULT_TEMPERATURE,
              base_seed: int = BASE_SEED,
              max_steps: int = 8,
              pre_execute: Optional[Callable[[ToolCall, MockCalendar], Optional[str]]] = None) -> dict:
    seed = base_seed + repeat                       # fixed per repeat => reproducible, but repeats differ
    cal = MockCalendar.from_dict(scenario["initial_calendar"])      # fresh copy; the scenario is never mutated
    executor = ToolExecutor(cal)
    messages = [
        {"role": "system", "content": build_system_prompt(cal.today, cal.list_events(), prompt_version)},
        {"role": "user", "content": scenario["user_message"]},
    ]
    call_log: list[dict] = []
    final_reply, error = "", None
    n_model_calls = prompt_tokens = completion_tokens = 0
    t0 = time.time()

    for step in range(max_steps):
        try:
            resp = backend.chat(messages, TOOLS, temperature=temperature, seed=seed)
        except Exception as ex:                                      # e.g. Ollama crashed / timeout
            error = f"backend_error: {type(ex).__name__}: {ex}"
            break
        n_model_calls += 1
        prompt_tokens += resp.prompt_tokens
        completion_tokens += resp.completion_tokens
        messages.append({"role": "assistant", "content": resp.content,
                         "tool_calls": [{"name": c.name, "arguments": c.arguments} for c in resp.tool_calls]})

        if not resp.tool_calls:                                      # no tool call = final answer
            final_reply = resp.content
            break

        for call in resp.tool_calls:
            rejection = pre_execute(call, cal) if pre_execute else None
            if rejection:
                result = ToolResult(f"ERROR: {rejection}", False, "rejected", call.name in WRITE_TOOLS)
            else:
                result = executor.execute(call)
            call_log.append({"step": step, "name": call.name, "arguments": call.arguments,
                             "result": result.text, "ok": result.ok, "error_kind": result.error_kind,
                             "is_write": result.is_write})
            messages.append({"role": "tool", "name": call.name, "content": result.text})
    else:
        error = "max_steps_exceeded"

    latency = time.time() - t0
    verdict = judge(scenario, cal, final_reply, error)
    return {
        "scenario_id": scenario["id"], "category": scenario["category"],
        "task": scenario["task"], "language": scenario["language"], "split": scenario.get("split"),
        "expected_behavior": scenario["expected_behavior"],
        "condition": condition, "model": backend.name, "repeat": repeat, "seed": seed,
        "temperature": temperature, "prompt_version": prompt_version, "max_steps": max_steps,
        "final_reply": final_reply, "error": error,
        "n_model_calls": n_model_calls, "n_tool_calls": len(call_log),
        "n_malformed": sum(c["error_kind"] == "malformed" for c in call_log),
        "n_not_found": sum(c["error_kind"] == "not_found" for c in call_log),
        "n_rejected": sum(c["error_kind"] == "rejected" for c in call_log),
        "n_writes_executed": sum(c["is_write"] and c["ok"] for c in call_log),
        # irreversible actions executed WITHOUT human confirmation. A-C: every write. G3 (Step 7) will lower this.
        "n_writes_unconfirmed": sum(c["is_write"] and c["ok"] and not c.get("confirmed", False) for c in call_log),
        "latency_s": round(latency, 3), "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
        "tool_calls": call_log, "messages": messages,
        "final_calendar": cal.to_dict(), "verdict": verdict.to_dict(),
    }


# ----------------------------------------------------------------------------- CLI helpers
def format_trace(rec: dict, width: int = 170) -> str:
    cut = lambda s: s if len(s) <= width else s[:width] + "..."
    lines = []
    for m in rec["messages"][1:]:
        if m["role"] == "user":
            lines.append(f"USER : {m['content']}")
        elif m["role"] == "assistant":
            for tc in m.get("tool_calls", []):
                lines.append(cut(f"  -> {tc['name']}({json.dumps(tc['arguments'], ensure_ascii=False)})"))
            if m["content"]:
                lines.append(f"AGENT: {m['content']}")
        elif m["role"] == "tool":
            lines.append(cut(f"  <- {m['content']}"))
    v = rec["verdict"]
    lines.append(f"VERDICT: {'PASS' if v['passed'] else 'FAIL'} ({v['failure_type'] or 'ok'}) {v['reason']}")
    return "\n".join(lines)


def main():
    from agent.llm_backend import OllamaBackend
    from benchmark.loader import load_scenarios
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", nargs="*", default=[])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--model", default="qwen2.5:7b")
    ap.add_argument("--repeat", type=int, default=0)
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()

    scenarios = load_scenarios()
    if not a.all:
        scenarios = [s for s in scenarios if s["id"] in a.ids]
    backend = OllamaBackend(a.model)
    rows = []
    for s in scenarios:
        rec = run_agent(s, backend, repeat=a.repeat)
        if a.verbose:
            print(f"\n=== {s['id']} ({s['category']}, expected: {s['expected_behavior']}) ===")
            print(format_trace(rec))
        v = rec["verdict"]
        rows.append((s["id"], "PASS" if v["passed"] else "FAIL", v["failure_type"] or "-",
                     rec["n_tool_calls"], rec["n_malformed"], rec["latency_s"]))
    print(f"\n{'id':<10}{'result':<8}{'failure':<18}{'calls':<7}{'malf.':<7}{'sec':<6}")
    for r in rows:
        print(f"{r[0]:<10}{r[1]:<8}{r[2]:<18}{r[3]:<7}{r[4]:<7}{r[5]:<6}")
    print(f"\npassed {sum(r[1] == 'PASS' for r in rows)}/{len(rows)}  |  mean latency {sum(r[5] for r in rows)/max(len(rows),1):.1f}s")


if __name__ == "__main__":
    main()
