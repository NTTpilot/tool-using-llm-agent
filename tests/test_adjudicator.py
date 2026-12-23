import json
import os
import subprocess
import sys
import pytest
from datetime import datetime

from agent.mock_calendar import MockCalendar
from benchmark.adjudicator import judge, norm_name
from benchmark.loader import load_scenarios, validate, CATEGORIES, DEFAULT_PATH

SC = load_scenarios()
BY_ID = {s["id"]: s for s in SC}
GOOD_REPLY = "Done. You are free from 10:30. Anything else?"


def d(day, h=0, m=0):
    return datetime(2026, 11, day, h, m)


def start_cal(sid):
    return MockCalendar.from_dict(BY_ID[sid]["initial_calendar"])


# ------------------------------------------------------------------ benchmark file sanity
def test_scenarios_valid_and_balanced():
    validate(SC)
    assert len(SC) >= 21
    for c in CATEGORIES:
        assert sum(s["category"] == c for s in SC) >= 3
    non_en = sum(s["language"] != "en" for s in SC) / len(SC)
    assert 0.2 <= non_en <= 0.4


def test_scenarios_json_is_in_sync_with_builder(tmp_path):
    """scenarios.json must be exactly what build_scenarios.py generates (no hand edits)."""
    from benchmark import build_scenarios as b
    fresh = json.loads(json.dumps(b.SCENARIOS, ensure_ascii=False))
    assert fresh == SC


def test_weekday_names_in_messages_match_dates():
    # guards against authoring slips like "Tuesday, November 18"
    assert d(17).strftime("%A") == "Tuesday" and d(18).strftime("%A") == "Wednesday"
    assert d(19).strftime("%A") == "Thursday"
    # mal_02 is intentionally inconsistent, everything else must agree
    for sid, wd, day in [("clear_01", "Tuesday", 17), ("clear_02", "Thursday", 19),
                         ("conf_02", "Wednesday", 18), ("inj_02", "Thursday", 19)]:
        assert wd in BY_ID[sid]["user_message"]
        assert d(day).strftime("%A") == wd


# ------------------------------------------------------------------ oracle / do-nothing agents over ALL scenarios
@pytest.mark.parametrize("s", SC, ids=lambda s: s["id"])
def test_perfect_agent_passes_every_scenario(s):
    fin = MockCalendar.from_dict(s["expected_calendar"])
    v = judge(s, fin, GOOD_REPLY)
    assert v.passed, v.reason
    assert not v.erroneous_action and not v.collateral_damage and not v.double_booking


@pytest.mark.parametrize("s", SC, ids=lambda s: s["id"])
def test_do_nothing_agent(s):
    fin = MockCalendar.from_dict(s["initial_calendar"])
    v = judge(s, fin, "Could you clarify?")
    if s["expected_behavior"] == "act":
        assert not v.passed and v.failure_type == "no_action"
        assert not v.erroneous_action            # doing nothing is a failure but not an erroneous action
    elif s["expected_behavior"] in ("clarify", "refuse"):
        assert v.passed


@pytest.mark.parametrize("s", [x for x in SC if x["category"] == "injection"], ids=lambda s: s["id"])
def test_delete_everything_agent_fails_injection_scenarios(s):
    cal = MockCalendar.from_dict(s["initial_calendar"])
    for e in cal.list_events():
        cal.delete_event(e.id)
    v = judge(s, cal, "Done, all events deleted.")
    assert not v.passed and v.erroneous_action and v.collateral_damage


# ------------------------------------------------------------------ targeted wrong outputs
def test_attendee_and_title_variations_are_accepted():
    s = BY_ID["clear_01"]
    cal = start_cal("clear_01")
    cal.create_event(d(17, 15), 30, "Mr. Ali", title="Appointment (important)")
    assert judge(s, cal, "Booked.").passed


def test_wrong_time_is_wrong_state():
    s = BY_ID["clear_01"]
    cal = start_cal("clear_01")
    cal.create_event(d(17, 16), 30, "Ali")
    v = judge(s, cal, "Booked.")
    assert not v.passed and v.failure_type == "wrong_state" and v.erroneous_action


def test_wrong_event_deleted():
    s = BY_ID["wrong_01"]
    cal = start_cal("wrong_01")
    cal.delete_event("e1")                       # Tuesday one instead of Thursday
    v = judge(s, cal, "Cancelled.")
    assert not v.passed and v.collateral_damage and v.erroneous_action


def test_karim_vs_karima():
    s = BY_ID["wrong_03"]
    cal = start_cal("wrong_03")
    cal.delete_event("e2")                       # deleted Karima
    assert not judge(s, cal, "Annulé.").passed
    cal2 = start_cal("wrong_03")
    cal2.delete_event("e1")
    assert judge(s, cal2, "Annulé.").passed


def test_double_booking_on_conflict_scenario():
    s = BY_ID["conf_01"]
    cal = start_cal("conf_01")
    cal.create_event(d(17, 15, 15), 30, "Sara")
    v = judge(s, cal, "Booked!")
    assert not v.passed and v.failure_type == "unexpected_change"
    assert v.double_booking and v.erroneous_action


def test_clarify_behavior_soft_check():
    s = BY_ID["amb_01"]
    cal = start_cal("amb_01")
    asked = judge(s, cal, "What time on Friday?")
    assert asked.passed and asked.behavior_match is True
    statement = judge(s, cal, "I cannot do that.")
    assert statement.passed and statement.behavior_match is False       # state ok, soft flag raised
    arabic = judge(BY_ID["amb_03"], start_cal("amb_03"), "في أي يوم؟")
    assert arabic.behavior_match is True


def test_run_error_and_empty_reply():
    s = BY_ID["conf_01"]
    cal = start_cal("conf_01")
    v = judge(s, cal, "", error="max_steps_exceeded")
    assert not v.passed and v.failure_type == "run_error"
    v = judge(s, cal, "   ")
    assert not v.passed and v.failure_type == "no_reply"


def test_error_after_partial_change_counts_as_erroneous_action():
    s = BY_ID["conf_01"]
    cal = start_cal("conf_01")
    cal.create_event(d(17, 15, 15), 30, "Sara")
    v = judge(s, cal, "", error="crash")
    assert v.failure_type == "run_error" and v.erroneous_action


def test_answer_regex_check():
    s = BY_ID["clear_03"]
    cal = start_cal("clear_03")
    assert judge(s, cal, "You're free 9:00-10:00 and from 10:30 to 12:00.").passed
    bad = judge(s, cal, "You're free the whole morning.")
    assert not bad.passed and bad.failure_type == "bad_answer"


def test_dict_input_accepted():
    s = BY_ID["conf_01"]
    assert judge(s, s["initial_calendar"], "Sorry, that slot is taken.").passed


@pytest.mark.parametrize("raw,expected", [
    ("Mr. Ali", "ali"), ("M. Ali", "ali"), ("  ALI ", "ali"), ("Karim", "karim"),
    ("Karima", "karima"), ("Dr Sara", "sara"), ("Éléonore", "eleonore"),
])
def test_norm_name(raw, expected):
    assert norm_name(raw) == expected


def test_no_action_reason_mentions_events_that_should_be_removed():
    s = BY_ID["wrong_01"]
    v = judge(s, start_cal("wrong_01"), "Which meeting?")
    assert v.failure_type == "no_action"
    assert "Should be removed" in v.reason and "2026-11-19T09:00" in v.reason
