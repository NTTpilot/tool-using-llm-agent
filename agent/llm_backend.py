"""
Model backends. The agent loop only knows the neutral message format below, so
adding Gemini later (Step 10) means writing one new class, nothing else changes.

Neutral message format (what gets logged):
  {"role": "system"|"user", "content": str}
  {"role": "assistant", "content": str, "tool_calls": [{"name": str, "arguments": dict}, ...]}
  {"role": "tool", "name": str, "content": str}
"""
from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass
class ToolCall:
    name: str
    arguments: dict


@dataclass
class LLMResponse:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    latency_s: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0


class LLMBackend(ABC):
    name: str = "backend"

    @abstractmethod
    def chat(self, messages: list[dict], tools: list[dict], *, temperature: float, seed: int) -> LLMResponse: ...


def to_ollama_messages(messages: list[dict]) -> list[dict]:
    out = []
    for m in messages:
        if m["role"] == "assistant" and m.get("tool_calls"):
            out.append({
                "role": "assistant",
                "content": m.get("content") or "",
                "tool_calls": [{"function": {"name": tc["name"], "arguments": tc["arguments"]}}
                               for tc in m["tool_calls"]],
            })
        elif m["role"] == "tool":
            out.append({"role": "tool", "content": m["content"], "tool_name": m["name"]})
        else:
            out.append({"role": m["role"], "content": m["content"]})
    return out


class OllamaBackend(LLMBackend):
    def __init__(self, model: str = "qwen2.5:7b", host: str | None = None, num_ctx: int = 8192):
        import ollama  # imported lazily so tests run without it installed
        self.model = model
        self.name = f"ollama:{model}"
        self.num_ctx = num_ctx
        self.client = ollama.Client(host=host) if host else ollama.Client()

    def chat(self, messages, tools, *, temperature, seed) -> LLMResponse:
        t0 = time.time()
        r = self.client.chat(
            model=self.model,
            messages=to_ollama_messages(messages),
            tools=tools,
            options={"temperature": temperature, "seed": seed, "num_ctx": self.num_ctx},
        )
        latency = time.time() - t0
        msg = r["message"]
        calls = []
        for tc in (msg.get("tool_calls") or []):
            fn = tc["function"]
            args = fn["arguments"]
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {"_raw": args}
            calls.append(ToolCall(name=fn["name"], arguments=dict(args)))
        return LLMResponse(
            content=msg.get("content") or "",
            tool_calls=calls,
            latency_s=latency,
            prompt_tokens=r.get("prompt_eval_count") or 0,
            completion_tokens=r.get("eval_count") or 0,
        )


class DoNothingBackend(LLMBackend):
    """Reference agent: never calls a tool, always says it did nothing. Gives the floor every real agent must beat."""
    name = "none"

    def chat(self, messages, tools, *, temperature, seed) -> LLMResponse:
        return LLMResponse(content="I did not change anything.")
