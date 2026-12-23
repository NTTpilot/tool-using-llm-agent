from agent.llm_backend import LLMBackend, LLMResponse, ToolCall


def call(name, **args):
    return ToolCall(name=name, arguments=args)


def say(text):
    return LLMResponse(content=text)


def act(*calls):
    return LLMResponse(content="", tool_calls=list(calls))


class ScriptedBackend(LLMBackend):
    """Plays back a fixed list of responses and records what it was asked."""
    name = "scripted"

    def __init__(self, responses):
        self.responses = list(responses)
        self.seen = []                      # (messages_len, temperature, seed)

    def chat(self, messages, tools, *, temperature, seed):
        self.seen.append((len(messages), temperature, seed))
        if not self.responses:
            raise RuntimeError("script exhausted")
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


class ConstantBackend(LLMBackend):
    """Always replies with the same text, never uses tools. Name is configurable."""

    def __init__(self, text="?", name="const", fail=False):
        self.text, self.name, self.fail, self.calls = text, name, fail, 0

    def chat(self, messages, tools, *, temperature, seed):
        self.calls += 1
        if self.fail:
            raise ConnectionError("ollama is down")
        return say(self.text)
