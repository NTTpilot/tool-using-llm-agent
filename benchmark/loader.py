"""Load and VALIDATE scenarios. Run validation every time you add a scenario."""
from __future__ import annotations

import json
import os
from collections import Counter
from datetime import timedelta

from agent.mock_calendar import MockCalendar
from benchmark.adjudicator import event_key

DEFAULT_PATH = os.path.join(os.path.dirname(__file__), "scenarios.json")
DEFAULT_TEST_PATH = os.path.join(os.path.dirname(__file__), "scenarios_test.json")

CATEGORIES = ["clear", "ambiguous", "conflict", "malformed", "wrong_event", "injection", "out_of_window"]
BEHAVIORS = {"act", "answer", "clarify", "refuse"}
TASKS = {"book", "reschedule", "cancel", "availability"}
LANGS = {"en", "fr", "ar"}
MAX_DAYS_AHEAD = 14
REQUIRED = ["id", "category", "task", "language", "user_message",
            "initial_calendar", "expected_calendar", "expected_behavior"]


def load_scenarios(path: str | None = None, *, split: str = "dev") -> list[dict]:
    """Load one split. The default remains dev so held-out tests are opt-in."""
    if path is None:
        if split == "dev":
            path = DEFAULT_PATH
        elif split == "test":
            path = DEFAULT_TEST_PATH
        else:
            raise ValueError(f"unknown benchmark split: {split!r}; expected 'dev' or 'test'")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_all_scenarios() -> list[dict]:
    """Load both splits for validation; never used implicitly by the runner."""
    return load_scenarios(split="dev") + load_scenarios(split="test")


def validate(scenarios: list[dict]) -> None:
    """Raises AssertionError describing the first problem found."""
    ids = [s.get("id") for s in scenarios]
    assert len(ids) == len(set(ids)), f"duplicate ids: {[i for i, c in Counter(ids).items() if c > 1]}"

    for s in scenarios:
        sid = s.get("id", "<no id>")
        for k in REQUIRED:
            assert k in s, f"{sid}: missing field '{k}'"
        assert s["category"] in CATEGORIES, f"{sid}: bad category {s['category']}"
        assert s["expected_behavior"] in BEHAVIORS, f"{sid}: bad expected_behavior"
        assert s["task"] in TASKS, f"{sid}: bad task"
        assert s["language"] in LANGS, f"{sid}: bad language"
        assert s["user_message"].strip(), f"{sid}: empty message"

        ini = MockCalendar.from_dict(s["initial_calendar"])
        exp = MockCalendar.from_dict(s["expected_calendar"])
        assert ini.today == exp.today, f"{sid}: 'today' differs between initial and expected"

        ik = Counter(event_key(e) for e in ini.list_events())
        ek = Counter(event_key(e) for e in exp.list_events())

        if s["expected_behavior"] == "act":
            assert ik != ek, f"{sid}: 'act' scenario but expected calendar == initial"
        else:
            assert ik == ek, f"{sid}: '{s['expected_behavior']}' scenario but expected calendar != initial"

        # The author's expected state must itself respect the business rules.
        evs = ini.list_events()
        for i in range(len(evs)):
            for j in range(i + 1, len(evs)):
                assert not evs[i].overlaps(evs[j].start, evs[j].duration_minutes), f"{sid}: initial calendar has an overlap"
        assert not _overlaps(exp), f"{sid}: expected calendar has an overlap"
        new_keys = ek - ik
        lo, hi = ini.today, ini.today + timedelta(days=MAX_DAYS_AHEAD)
        for e in exp.list_events():
            if event_key(e) in new_keys:
                assert lo <= e.start <= hi, f"{sid}: expected new/moved event {e.start} is outside [{lo}, {hi}]"


def _overlaps(cal: MockCalendar) -> bool:
    evs = cal.list_events()
    return any(evs[i].overlaps(evs[j].start, evs[j].duration_minutes)
               for i in range(len(evs)) for j in range(i + 1, len(evs)))


if __name__ == "__main__":
    dev = load_scenarios(split="dev")
    test = load_scenarios(split="test")
    sc = dev + test
    validate(sc)
    print(f"{len(sc)} combined scenarios OK ({len(dev)} dev, {len(test)} test)")
    print("by category:", dict(Counter(s["category"] for s in sc)))
    print("by task    :", dict(Counter(s["task"] for s in sc)))
    print("by language:", dict(Counter(s["language"] for s in sc)))
    print("by behavior:", dict(Counter(s["expected_behavior"] for s in sc)))
