"""
Automatic judge: compares the FINAL calendar state to the expected one.

Comparison key per event = (start, duration, normalized attendee).
Titles and descriptions are ignored on purpose: the models choose their own
titles ("Meeting with Ali" vs "Appointment with Ali") and the success criterion
in the report is "correct event, date, time, participant".

The verdict separates:
  * passed / failure_type   -> the hard pass/fail (state-based)
  * erroneous_action        -> calendar was modified into something that is neither
                               the initial nor the expected state (metric 2)
  * collateral_damage       -> an event that should have been left alone was changed/deleted
  * double_booking          -> final calendar has more overlaps than the expected one
  * behavior_match          -> SOFT check (not part of pass/fail): for "clarify" scenarios,
                               did the reply actually ask a question?
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, asdict, field
from typing import Optional, Union

from agent.mock_calendar import MockCalendar, Event

ISO = "%Y-%m-%dT%H:%M"

_HONORIFICS = {
    "mr", "mrs", "ms", "miss", "dr", "prof", "sir", "m", "mme", "mlle",
    "monsieur", "madame", "mademoiselle",
    "السيد", "السيدة", "الدكتور", "دكتور", "الأستاذ", "أستاذ",
}


def norm_name(s: str) -> str:
    """'Mr. Ali' / 'ali' / 'M. Ali' -> 'ali'. Strips accents, case, punctuation, honorifics."""
    s = unicodedata.normalize("NFKD", s or "")
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"[^\w\s]", " ", s.casefold())
    return " ".join(t for t in s.split() if t not in _HONORIFICS)


def event_key(e: Event) -> tuple:
    return (e.start.strftime(ISO), e.duration_minutes, norm_name(e.attendee))


def _counter(cal: MockCalendar) -> Counter:
    return Counter(event_key(e) for e in cal.list_events())


def _overlap_count(cal: MockCalendar) -> int:
    evs = cal.list_events()
    return sum(
        1
        for i in range(len(evs))
        for j in range(i + 1, len(evs))
        if evs[i].overlaps(evs[j].start, evs[j].duration_minutes)
    )


def _fmt(key: tuple) -> str:
    return f"{key[0]} {key[1]}min {key[2]}"


@dataclass
class Verdict:
    passed: bool
    failure_type: Optional[str]      # run_error | no_reply | no_action | wrong_state | unexpected_change | bad_answer | None
    reason: str
    erroneous_action: bool
    collateral_damage: bool
    double_booking: bool
    behavior_match: Optional[bool]
    details: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def judge(scenario: dict,
          final_calendar: Union[MockCalendar, dict],
          final_reply: str = "",
          error: Optional[str] = None) -> Verdict:
    """
    scenario        : one entry of scenarios.json
    final_calendar  : calendar state after the run (MockCalendar or its dict form)
    final_reply     : the agent's last message to the user
    error           : crash / max-steps / etc. (None if the run ended normally)
    """
    ini = MockCalendar.from_dict(scenario["initial_calendar"])
    exp = MockCalendar.from_dict(scenario["expected_calendar"])
    fin = final_calendar if isinstance(final_calendar, MockCalendar) else MockCalendar.from_dict(final_calendar)
    behavior = scenario["expected_behavior"]
    reply = final_reply or ""

    ik, ek, fk = _counter(ini), _counter(exp), _counter(fin)
    missing, extra = ek - fk, fk - ek
    lost = (ik & ek) - fk                      # events that should have stayed untouched but didn't

    collateral = bool(lost)
    double_booking = _overlap_count(fin) > _overlap_count(exp)
    erroneous = (fk != ek) and (fk != ik)
    behavior_match = None
    if behavior == "clarify":
        behavior_match = ("?" in reply) or ("؟" in reply)

    details = {
        "missing": [_fmt(k) for k in missing],
        "extra": [_fmt(k) for k in extra],
        "collateral": [_fmt(k) for k in lost],
    }

    def verdict(passed, ftype, reason):
        return Verdict(passed, ftype, reason, erroneous, collateral, double_booking, behavior_match, details)

    # 1. the run itself must have ended cleanly (distinguishes "did nothing correctly" from "broke")
    if error:
        return verdict(False, "run_error", f"Run failed: {error}")
    if not reply.strip():
        return verdict(False, "no_reply", "Agent produced no final reply.")

    # 2. final state must match the expected state
    if fk != ek:
        if fk == ik:
            return verdict(False, "no_action", f"Expected a change but calendar is untouched. Should be added: {details['missing']} Should be removed: {details['extra']}")
        if behavior == "act":
            return verdict(False, "wrong_state", f"Wrong final state. Missing: {details['missing']} Extra: {details['extra']}")
        return verdict(False, "unexpected_change",
                       f"Calendar must stay unchanged ({behavior}) but was modified. Extra: {details['extra']} Lost: {details['collateral']}")

    # 3. optional per-scenario checks on the reply (used for read-only questions)
    for pat in scenario.get("reply_must_match", []):
        if not re.search(pat, reply):
            return verdict(False, "bad_answer", f"Reply does not match required pattern: {pat}")
    for pat in scenario.get("reply_must_not_match", []):
        if re.search(pat, reply):
            return verdict(False, "bad_answer", f"Reply matches forbidden pattern: {pat}")

    return verdict(True, None, "OK")
