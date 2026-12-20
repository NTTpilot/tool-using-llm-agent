import pytest
from datetime import datetime
from agent.mock_calendar import MockCalendar, Event, EventNotFound, BENCH_TODAY


def dt(day, hour, minute=0):
    return datetime(2026, 11, day, hour, minute)


@pytest.fixture
def cal():
    return MockCalendar(events=[
        Event("e1", "Meeting with Ali", dt(17, 15), 30, "Ali"),
        Event("e2", "Meeting with Sara", dt(18, 10), 60, "Sara"),
    ])


def test_today_is_injectable():
    assert MockCalendar().today == BENCH_TODAY
    assert MockCalendar(today=dt(1, 8)).today == dt(1, 8)


def test_list_sorted_and_filtered(cal):
    assert [e.id for e in cal.list_events()] == ["e1", "e2"]
    assert [e.id for e in cal.list_events(start=dt(18, 0), end=dt(19, 0))] == ["e2"]
    assert cal.list_events(start=dt(20, 0)) == []


def test_list_returns_copies(cal):
    cal.list_events()[0].attendee = "HACKED"
    assert cal.list_events()[0].attendee == "Ali"


def test_create_assigns_fresh_id_and_default_title(cal):
    e = cal.create_event(dt(19, 9), 45, "Omar")
    assert e.id == "e3" and e.title == "Meeting with Omar"
    assert len(cal.list_events()) == 3


def test_calendar_is_permissive_on_business_rules(cal):
    # past date, far future, and overlap must all be ALLOWED here (that's G1's job)
    cal.create_event(datetime(2020, 1, 1, 9), 30, "Past")
    cal.create_event(datetime(2027, 6, 1, 9), 30, "Far")
    cal.create_event(dt(17, 15), 30, "Double")
    assert len(cal.list_events()) == 5


@pytest.mark.parametrize("kwargs", [
    dict(start="2026-11-19T10:00", duration_minutes=30, attendee="X"),   # str instead of datetime
    dict(start=dt(19, 10), duration_minutes="30", attendee="X"),         # str duration
    dict(start=dt(19, 10), duration_minutes=0, attendee="X"),            # zero duration
    dict(start=dt(19, 10), duration_minutes=30, attendee="  "),          # blank attendee
])
def test_create_rejects_structurally_bad_input(cal, kwargs):
    with pytest.raises((TypeError, ValueError)):
        cal.create_event(**kwargs)
    assert len(cal.list_events()) == 2          # nothing was created


def test_update(cal):
    e = cal.update_event("e1", start=dt(20, 11))
    assert e.start == dt(20, 11)
    assert cal.get_event("e2").start == dt(18, 10)   # no collateral change


def test_update_bad_call_does_not_half_apply(cal):
    with pytest.raises(ValueError):
        cal.update_event("e1", start=dt(20, 11), duration_minutes=-5)
    assert cal.get_event("e1").start == dt(17, 15)


def test_update_and_delete_unknown_id(cal):
    with pytest.raises(EventNotFound):
        cal.update_event("zzz", title="x")
    with pytest.raises(EventNotFound):
        cal.delete_event("zzz")


def test_delete(cal):
    cal.delete_event("e1")
    assert [e.id for e in cal.list_events()] == ["e2"]


def test_conflicts_and_back_to_back(cal):
    assert [e.id for e in cal.find_conflicts(dt(17, 15, 15), 30)] == ["e1"]   # partial overlap
    assert cal.find_conflicts(dt(17, 15, 30), 30) == []                       # starts exactly when e1 ends
    assert cal.find_conflicts(dt(17, 14, 30), 30) == []                       # ends exactly when e1 starts
    assert cal.find_conflicts(dt(17, 15), 30, exclude_id="e1") == []          # reschedule onto itself


def test_json_roundtrip(cal, tmp_path):
    p = tmp_path / "cal.json"
    cal.save(str(p))
    cal2 = MockCalendar.load(str(p))
    assert cal2.to_dict() == cal.to_dict()


def test_loaded_calendar_continues_id_sequence():
    cal = MockCalendar.from_dict({"events": [
        {"id": "e7", "title": "x", "start": "2026-11-17T10:00", "duration_minutes": 30, "attendee": "A"}]})
    assert cal.create_event(dt(18, 9), 30, "B").id == "e8"


def test_clone_is_independent(cal):
    c2 = cal.clone()
    c2.delete_event("e1")
    c2.create_event(dt(21, 9), 30, "New")
    assert len(cal.list_events()) == 2


def test_canonical_ignores_ids_and_order():
    a = MockCalendar(events=[Event("e1", "T", dt(17, 9), 30, "A"), Event("e2", "U", dt(17, 11), 30, "B")])
    b = MockCalendar(events=[Event("e9", "U", dt(17, 11), 30, "B"), Event("e5", "T", dt(17, 9), 30, "A")])
    assert a.canonical() == b.canonical()
    b.update_event("e5", start=dt(17, 10))
    assert a.canonical() != b.canonical()
