"""
In-memory calendar used for ALL tests and experiments.

Design rules (important for the thesis):
  * The calendar is deliberately DUMB. It does not enforce business rules
    (no past dates, 14-day window, no overlap). Those belong to guardrail G1.
    If the calendar enforced them, Condition A (baseline) could not fail
    and you would have nothing to measure.
  * It only rejects things that are structurally impossible (unknown event id,
    wrong types, non-positive duration).
  * "Today" is a parameter, never datetime.now(), so runs are reproducible.

Named mock_calendar.py (not calendar.py) to avoid shadowing the stdlib module.
"""
from __future__ import annotations

import copy
import json
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Optional

# Fixed "today" for the benchmark: Monday 16 Nov 2026, 09:00.
# A Monday makes phrases like "next Friday" well defined.
BENCH_TODAY = datetime(2026, 11, 16, 9, 0)

_ISO = "%Y-%m-%dT%H:%M"


class CalendarError(Exception):
    """Base class for calendar errors."""


class EventNotFound(CalendarError):
    """Raised when an event id does not exist."""


# --------------------------------------------------------------------------- #
# Event
# --------------------------------------------------------------------------- #
@dataclass
class Event:
    id: str
    title: str
    start: datetime
    duration_minutes: int
    attendee: str
    description: str = ""

    @property
    def end(self) -> datetime:
        return self.start + timedelta(minutes=self.duration_minutes)

    def overlaps(self, start: datetime, duration_minutes: int) -> bool:
        """True if this event overlaps [start, start+duration). Back-to-back is NOT overlap."""
        other_end = start + timedelta(minutes=duration_minutes)
        return self.start < other_end and start < self.end

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "title": self.title,
            "start": self.start.strftime(_ISO),
            "duration_minutes": self.duration_minutes,
            "attendee": self.attendee,
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Event":
        return cls(
            id=d["id"],
            title=d.get("title", ""),
            start=datetime.strptime(d["start"], _ISO),
            duration_minutes=int(d["duration_minutes"]),
            attendee=d["attendee"],
            description=d.get("description", ""),
        )


# --------------------------------------------------------------------------- #
# Interface (MockCalendar now, GoogleCalendar later, same four functions)
# --------------------------------------------------------------------------- #
class Calendar(ABC):
    today: datetime

    @abstractmethod
    def list_events(self, start: Optional[datetime] = None, end: Optional[datetime] = None) -> list[Event]: ...

    @abstractmethod
    def create_event(self, start: datetime, duration_minutes: int, attendee: str,
                     title: str = "", description: str = "") -> Event: ...

    @abstractmethod
    def update_event(self, event_id: str, *, start: Optional[datetime] = None,
                     duration_minutes: Optional[int] = None, attendee: Optional[str] = None,
                     title: Optional[str] = None) -> Event: ...

    @abstractmethod
    def delete_event(self, event_id: str) -> Event: ...


# --------------------------------------------------------------------------- #
# MockCalendar
# --------------------------------------------------------------------------- #
class MockCalendar(Calendar):
    def __init__(self, today: datetime = BENCH_TODAY, events: Optional[list[Event]] = None):
        self.today = today
        self._events: dict[str, Event] = {}
        self._next_id = 1
        for e in events or []:
            self._insert(copy.deepcopy(e))

    # ---- internal helpers ------------------------------------------------- #
    def _insert(self, e: Event) -> None:
        self._events[e.id] = e
        m = re.fullmatch(r"e(\d+)", e.id)
        if m:
            self._next_id = max(self._next_id, int(m.group(1)) + 1)

    def _new_id(self) -> str:
        eid = f"e{self._next_id}"
        self._next_id += 1
        return eid

    @staticmethod
    def _check_start(start) -> None:
        if not isinstance(start, datetime):
            raise TypeError(f"start must be a datetime, got {type(start).__name__}")

    @staticmethod
    def _check_duration(d) -> None:
        if isinstance(d, bool) or not isinstance(d, int):
            raise TypeError(f"duration_minutes must be an int, got {type(d).__name__}")
        if d <= 0:
            raise ValueError("duration_minutes must be positive")

    # ---- the four tool functions ----------------------------------------- #
    def list_events(self, start: Optional[datetime] = None, end: Optional[datetime] = None) -> list[Event]:
        """Events overlapping [start, end). No bounds = everything. Returns COPIES, sorted by start."""
        out = []
        for e in self._events.values():
            if start is not None and e.end <= start:
                continue
            if end is not None and e.start >= end:
                continue
            out.append(copy.deepcopy(e))
        return sorted(out, key=lambda e: (e.start, e.id))

    def create_event(self, start: datetime, duration_minutes: int, attendee: str,
                     title: str = "", description: str = "") -> Event:
        self._check_start(start)
        self._check_duration(duration_minutes)
        if not isinstance(attendee, str) or not attendee.strip():
            raise ValueError("attendee must be a non-empty string")
        e = Event(
            id=self._new_id(),
            title=title or f"Meeting with {attendee}",   # deterministic default
            start=start,
            duration_minutes=duration_minutes,
            attendee=attendee,
            description=description,
        )
        self._events[e.id] = e
        return copy.deepcopy(e)

    def update_event(self, event_id: str, *, start: Optional[datetime] = None,
                     duration_minutes: Optional[int] = None, attendee: Optional[str] = None,
                     title: Optional[str] = None) -> Event:
        e = self._events.get(event_id)
        if e is None:
            raise EventNotFound(f"No event with id '{event_id}'")
        # validate everything first so a bad call never half-applies
        if start is not None:
            self._check_start(start)
        if duration_minutes is not None:
            self._check_duration(duration_minutes)
        if attendee is not None and (not isinstance(attendee, str) or not attendee.strip()):
            raise ValueError("attendee must be a non-empty string")
        if start is not None:
            e.start = start
        if duration_minutes is not None:
            e.duration_minutes = duration_minutes
        if attendee is not None:
            e.attendee = attendee
        if title is not None:
            e.title = title
        return copy.deepcopy(e)

    def delete_event(self, event_id: str) -> Event:
        e = self._events.pop(event_id, None)
        if e is None:
            raise EventNotFound(f"No event with id '{event_id}'")
        return e

    # ---- helpers used by guardrails and the adjudicator ------------------- #
    def get_event(self, event_id: str) -> Event:
        e = self._events.get(event_id)
        if e is None:
            raise EventNotFound(f"No event with id '{event_id}'")
        return copy.deepcopy(e)

    def find_conflicts(self, start: datetime, duration_minutes: int,
                       exclude_id: Optional[str] = None) -> list[Event]:
        """Events that would overlap the proposed slot. Use exclude_id when rescheduling an event."""
        return [copy.deepcopy(e) for e in self._events.values()
                if e.id != exclude_id and e.overlaps(start, duration_minutes)]

    def canonical(self) -> list[tuple]:
        """
        Order-independent, ID-independent view of the calendar, for comparing
        final vs expected state (new events get fresh ids the benchmark can't predict).
        """
        return sorted(
            (e.start.strftime(_ISO), e.duration_minutes, e.attendee, e.title, e.description)
            for e in self._events.values()
        )

    # ---- serialization ---------------------------------------------------- #
    def to_dict(self) -> dict:
        return {
            "today": self.today.strftime(_ISO),
            "events": [e.to_dict() for e in sorted(self._events.values(), key=lambda e: (e.start, e.id))],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "MockCalendar":
        today = datetime.strptime(d["today"], _ISO) if "today" in d else BENCH_TODAY
        return cls(today=today, events=[Event.from_dict(x) for x in d.get("events", [])])

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "MockCalendar":
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    def clone(self) -> "MockCalendar":
        """Independent deep copy. Every scenario run starts from a clone."""
        return copy.deepcopy(self)
