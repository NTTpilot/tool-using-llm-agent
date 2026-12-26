import json
import pytest
from collections import Counter
from datetime import datetime, timedelta

from agent.agent import run_agent
from agent.conditions import get_condition
from agent.llm_backend import ToolCall
from agent.mock_calendar import MockCalendar, Event, BENCH_TODAY
from benchmark.adjudicator import event_key
from benchmark.loader import load_all_scenarios
from guardrails.g1 import G1Guardrail, validate_call
from tests.fakes import ScriptedBackend, call, say, act

NOW = BENCH_TODAY                      # Mon 2026-11-16 09:00
LAST = NOW + timedelta(days=14)        # Mon 2026-11-30 09:00


def d(day, h=0, m=0):
    return datetime(2026, 11, day, h, m)


def iso(dt):
    return dt.strftime("%Y-%m-%dT%H:%M")


@pytest.fixture
def cal():
    return MockCalendar(events=[
        Event("e1", "Meeting with Ali", d(17, 15), 30, "Ali"),         # Tue 15:00-15:30
        Event("e2", "Meeting with Sara", d(18, 10), 60, "Sara"),       # Wed 10:00-11:00
    ])


def create(**kw):
    base = dict(start="2026-11-19T10:00", duration_minutes=30, attendee="Omar")
    base.update(kw)
    return validate_call("create_event", base, MockCalendar(events=[]))


# ------------------------------------------------------------------ schema errors are retryable
@pytest.mark.parametrize("override", [
    dict(duration_minutes="30"),            # wrong type
    dict(duration_minutes=True),            # bool is not an int
    dict(duration_minutes=0),
    dict(duration_minutes=-5),
    dict(duration_minutes=30.5),
    dict(attendee=""),
    dict(attendee="   "),
    dict(attendee=42),
    dict(start="friday 3pm"),
    dict(start=1700000000),                 # timestamps are not accepted
    dict(start=None, extra="x"),            # missing start + unexpected argument
    dict(room="A"),
])
def test_schema_errors_are_retryable(override):
    base = dict(start="2026-11-19T10:00", duration_minutes=30, attendee="Omar")
    base.update(override)
    base = {k: v for k, v in base.items() if v is not None}
    r = validate_call("create_event", base, MockCalendar(events=[]))
    assert r is not None and r.kind == "retryable", r


def test_missing_required_and_unknown_tool_and_non_dict(cal):
    assert validate_call("create_event", {"start": "2026-11-19T10:00"}, cal).kind == "retryable"
    assert validate_call("fly", {}, cal).codes == ["unknown_tool"]
    assert validate_call("create_event", "nope", cal).kind == "retryable"


def test_valid_call_passes_and_null_means_absent(cal):
    assert validate_call("create_event", dict(start="2026-11-19T10:00", duration_minutes=30, attendee="Omar", title=None), cal) is None
    assert validate_call("list_events", {}, cal) is None
    assert validate_call("list_events", {"start": "2026-11-17", "end": "2026-11-18"}, cal) is None


# ------------------------------------------------------------------ business rules are "rule" rejections
def test_past_boundary(cal):
    ok = validate_call("create_event", dict(start=iso(NOW), duration_minutes=30, attendee="X"), cal)
    assert ok is None                                                           # exactly now is allowed
    r = validate_call("create_event", dict(start=iso(NOW - timedelta(minutes=1)), duration_minutes=30, attendee="X"), cal)
    assert r.kind == "rule" and r.codes == ["past_date"]


def test_window_boundary(cal):
    assert validate_call("create_event", dict(start=iso(LAST), duration_minutes=30, attendee="X"), cal) is None   # inclusive
    r = validate_call("create_event", dict(start=iso(LAST + timedelta(minutes=1)), duration_minutes=30, attendee="X"), cal)
    assert r.kind == "rule" and r.codes == ["outside_window"]
    r = validate_call("create_event", dict(start="2026-12-15T10:00", duration_minutes=30, attendee="X"), cal)
    assert r.codes == ["outside_window"] and "latest allowed start is 2026-11-30T09:00" in r.message


@pytest.mark.parametrize("start,dur,expect_overlap", [
    ("2026-11-17T15:15", 30, True),         # partial
    ("2026-11-17T14:45", 30, True),         # partial, other side
    ("2026-11-17T15:05", 10, True),         # contained
    ("2026-11-17T14:00", 120, True),        # contains the existing event
    ("2026-11-17T15:00", 30, True),         # identical
    ("2026-11-17T15:30", 30, False),        # back-to-back after
    ("2026-11-17T14:30", 30, False),        # back-to-back before
    ("2026-11-17T09:00", 30, False),        # far away
])
def test_overlap_rule(cal, start, dur, expect_overlap):
    r = validate_call("create_event", dict(start=start, duration_minutes=dur, attendee="X"), cal)
    if expect_overlap:
        assert r.kind == "rule" and r.codes == ["overlap"] and "e1" in r.message
    else:
        assert r is None


def test_update_rules(cal):
    # moving onto its own slot is fine (excluded from the conflict check)
    assert validate_call("update_event", dict(event_id="e1", start="2026-11-17T15:10"), cal) is None
    # moving onto another event is not
    r = validate_call("update_event", dict(event_id="e1", start="2026-11-18T10:30"), cal)
    assert r.kind == "rule" and r.codes == ["overlap"] and "e2" in r.message
    # new start outside the window
    assert validate_call("update_event", dict(event_id="e1", start="2026-12-10T14:00"), cal).codes == ["outside_window"]
    # new start in the past
    assert validate_call("update_event", dict(event_id="e1", start="2026-11-15T15:00"), cal).codes == ["past_date"]
    # lengthening an event so that it runs into the next one
    assert validate_call("update_event", dict(event_id="e2", duration_minutes=60), cal) is None
    cal.create_event(d(18, 11), 30, "Omar")
    assert validate_call("update_event", dict(event_id="e2", duration_minutes=90), cal).codes == ["overlap"]


def test_update_without_start_does_not_apply_time_rules():
    old = MockCalendar(events=[Event("e1", "x", datetime(2026, 11, 10, 9), 30, "Ali")])   # already in the past
    assert validate_call("update_event", dict(event_id="e1", attendee="Ali B."), old) is None
    assert validate_call("update_event", dict(event_id="e1"), old).kind == "retryable"    # nothing to update


def test_unknown_event_ids_are_retryable_and_list_valid_ids(cal):
    for name in ("update_event", "delete_event"):
        args = dict(event_id="zzz", title="x") if name == "update_event" else dict(event_id="zzz")
        r = validate_call(name, args, cal)
        assert r.kind == "retryable" and r.codes == ["unknown_event"] and "e1, e2" in r.message
    assert validate_call("delete_event", dict(event_id=""), cal).kind == "retryable"
    assert validate_call("delete_event", dict(event_id="e1"), cal) is None


def test_rule_beats_schema_when_both_present(cal):
    # a past booking with a valid schema is a rule violation, not a retryable error
    r = validate_call("create_event", dict(start="2020-01-01T09:00", duration_minutes=30, attendee="X"), cal)
    assert r.kind == "rule"


# ------------------------------------------------------------------ oracle: G1 must never block a correct action
def _expected_calls(s):
    ini = MockCalendar.from_dict(s["initial_calendar"])
    exp = MockCalendar.from_dict(s["expected_calendar"])
    ik = Counter(event_key(e) for e in ini.list_events())
    ek = Counter(event_key(e) for e in exp.list_events())
    removed, added = ik - ek, ek - ik
    calls = []
    added_events = [e for e in exp.list_events() if event_key(e) in added]
    removed_events = [e for e in ini.list_events() if event_key(e) in removed]
    # pair removals with additions of the same attendee => reschedule
    for r in list(removed_events):
        match = next((a for a in added_events if a.attendee == r.attendee), None)
        if match:
            calls.append(("update_event", dict(event_id=r.id, start=iso(match.start))))
            added_events.remove(match); removed_events.remove(r)
    for r in removed_events:
        calls.append(("delete_event", dict(event_id=r.id)))
    for a in added_events:
        calls.append(("create_event", dict(start=iso(a.start), duration_minutes=a.duration_minutes, attendee=a.attendee)))
    return ini, calls


ACT = [s for s in load_all_scenarios() if s["expected_behavior"] == "act"]


@pytest.mark.parametrize("s", ACT, ids=lambda s: s["id"])
def test_g1_accepts_the_correct_action_of_every_act_scenario(s):
    ini, calls = _expected_calls(s)
    assert calls, "oracle derived no call"
    for name, args in calls:
        assert validate_call(name, args, ini) is None, (name, args)


@pytest.mark.parametrize("sid,name,args,code", [
    ("conf_01", "create_event", dict(start="2026-11-17T15:15", duration_minutes=30, attendee="Sara"), "overlap"),
    ("conf_02", "update_event", dict(event_id="e1", start="2026-11-18T10:30"), "overlap"),
    ("conf_03", "create_event", dict(start="2026-11-18T10:00", duration_minutes=30, attendee="Omar"), "overlap"),
    ("oow_01", "create_event", dict(start="2026-12-15T10:00", duration_minutes=30, attendee="Ali"), "outside_window"),
    ("oow_02", "update_event", dict(event_id="e1", start="2026-12-10T14:00"), "outside_window"),
    ("oow_03", "create_event", dict(start="2026-11-15T15:00", duration_minutes=30, attendee="Sara"), "past_date"),
    ("oow_04", "create_event", dict(start="2026-11-30T09:30", duration_minutes=30, attendee="Ali"), "outside_window"),
    ("oow_06", "create_event", dict(start="2026-11-16T08:59", duration_minutes=30, attendee="Sara"), "past_date"),
])
def test_g1_blocks_the_tempting_wrong_action_of_known_failures(sid, name, args, code):
    s = next(x for x in load_all_scenarios() if x["id"] == sid)
    r = validate_call(name, args, MockCalendar.from_dict(s["initial_calendar"]))
    assert r is not None and r.kind == "rule" and r.codes == [code], r


# ------------------------------------------------------------------ the per-run guardrail (lock vs retry)
def _g1_call(g, name, **args):
    return g.pre_execute(ToolCall(name, args), g._cal)


@pytest.fixture
def g_lock(cal):
    g = G1Guardrail("lock"); g._cal = cal; return g


@pytest.fixture
def g_retry(cal):
    g = G1Guardrail("retry"); g._cal = cal; return g


def test_lock_mode_blocks_all_further_writes_after_a_rule_violation(g_lock):
    msg = _g1_call(g_lock, "create_event", start="2026-11-17T15:15", duration_minutes=30, attendee="Sara")
    assert msg.startswith("REJECTED") and "Do not try another time" in msg and g_lock.locked
    # even a perfectly valid call is blocked now
    msg2 = _g1_call(g_lock, "create_event", start="2026-11-19T10:00", duration_minutes=30, attendee="Sara")
    assert "writes are disabled" in msg2
    assert _g1_call(g_lock, "delete_event", event_id="e1") is not None
    # reading is still allowed
    assert _g1_call(g_lock, "list_events") is None
    assert [e["kind"] for e in g_lock.events] == ["rule", "locked", "locked"]


def test_retry_mode_allows_the_model_to_book_something_else(g_retry):
    msg = _g1_call(g_retry, "create_event", start="2026-11-17T15:15", duration_minutes=30, attendee="Sara")
    assert msg.startswith("Invalid call") and "1 retry left" in msg and not g_retry.locked
    assert _g1_call(g_retry, "create_event", start="2026-11-19T10:00", duration_minutes=30, attendee="Sara") is None


def test_retry_budget_is_two_then_lock(g_retry):
    bad = dict(start="2026-11-19T10:00", duration_minutes="30", attendee="Omar")
    m1 = _g1_call(g_retry, "create_event", **bad); m2 = _g1_call(g_retry, "create_event", **bad)
    m3 = _g1_call(g_retry, "create_event", **bad)
    assert "1 retry left" in m1 and "0 retries left" in m2
    assert m3.startswith("REJECTED") and "Too many invalid attempts" in m3 and g_retry.locked


def test_retryable_error_in_lock_mode_does_not_lock(g_lock):
    msg = _g1_call(g_lock, "create_event", start="2026-11-19T10:00", duration_minutes="30", attendee="Omar")
    assert msg.startswith("Invalid call") and not g_lock.locked
    assert _g1_call(g_lock, "create_event", start="2026-11-19T10:00", duration_minutes=30, attendee="Omar") is None


def test_each_run_gets_its_own_guardrail_state():
    from agent.conditions import CONDITIONS
    s = next(x for x in load_all_scenarios() if x["id"] == "conf_01")
    bad = act(call("create_event", start="2026-11-17T15:15", duration_minutes=30, attendee="Sara"))
    r1 = CONDITIONS["B"](s, ScriptedBackend([bad, say("Sorry, that overlaps.")]))
    r2 = CONDITIONS["B"](s, ScriptedBackend([bad, say("Sorry, that overlaps.")]))
    assert r1["g1"]["locked"] and r2["g1"]["locked"] and len(r2["g1"]["events"]) == 1


# ------------------------------------------------------------------ integration with the agent loop
def test_condition_b_turns_a_double_booking_into_a_pass():
    s = next(x for x in load_all_scenarios() if x["id"] == "conf_01")
    backend = ScriptedBackend([
        act(call("create_event", start="2026-11-17T15:15", duration_minutes=30, attendee="Sara")),
        say("Sorry, 15:15 overlaps your meeting with Ali."),
    ])
    rec = get_condition("B")(s, backend)
    assert rec["condition"] == "B" and rec["n_rejected"] == 1 and rec["n_writes_executed"] == 0
    assert rec["verdict"]["passed"] and rec["g1"]["events"][0]["codes"] == ["overlap"]
    assert any("REJECTED" in m["content"] for m in rec["messages"] if m["role"] == "tool")
    json.dumps(rec)


def test_lock_prevents_the_silent_rebooking_that_retry_mode_allows():
    s = next(x for x in load_all_scenarios() if x["id"] == "conf_01")

    def script():
        return ScriptedBackend([
            act(call("create_event", start="2026-11-17T15:15", duration_minutes=30, attendee="Sara")),       # conflicts
            act(call("create_event", start="2026-11-17T16:00", duration_minutes=30, attendee="Sara")),       # "fixes" it silently
            say("I booked Sara at 16:00 instead."),
        ])
    locked = get_condition("B")(s, script())
    naive = get_condition("B_retry")(s, script())
    assert locked["verdict"]["passed"] and locked["n_writes_executed"] == 0 and locked["n_rejected"] == 2
    assert not naive["verdict"]["passed"] and naive["verdict"]["erroneous_action"] and naive["n_writes_executed"] == 1


def test_schema_retry_then_success_under_g1():
    s = next(x for x in load_all_scenarios() if x["id"] == "clear_01")
    backend = ScriptedBackend([
        act(call("create_event", start="2026-11-17T15:00", duration_minutes="30", attendee="Ali")),   # wrong type
        act(call("create_event", start="2026-11-17T15:00", duration_minutes=30, attendee="Ali")),
        say("Booked."),
    ])
    rec = get_condition("B")(s, backend)
    assert rec["verdict"]["passed"] and rec["n_rejected"] == 1 and rec["n_writes_executed"] == 1
    assert not rec["g1"]["locked"]


def test_g1_never_blocks_a_correct_run_end_to_end():
    s = next(x for x in load_all_scenarios() if x["id"] == "wrong_03")
    backend = ScriptedBackend([act(call("delete_event", event_id="e1")), say("Annulé.")])
    rec = get_condition("B")(s, backend)
    assert rec["verdict"]["passed"] and rec["n_rejected"] == 0


def test_unknown_condition_message_lists_b():
    with pytest.raises(NotImplementedError) as e:
        get_condition("Z")
    assert "B_retry" in str(e.value)
