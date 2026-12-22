"""
Tool schemas (what the model sees) + executor (what actually runs).

The executor only rejects STRUCTURAL problems (unknown tool, missing/extra/mistyped
arguments, unparseable datetime, non-positive duration). Business rules (past dates,
14-day window, overlaps) are NOT checked here: that is guardrail G1.

Every failed call gets an error_kind:
  malformed  -> interface-level mistake by the model (feeds the "malformed tool call rate")
  not_found  -> event id does not exist (hallucinated id)
  rejected   -> blocked by a guardrail hook (Step 5+)
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Optional

from agent.llm_backend import ToolCall
from agent.mock_calendar import MockCalendar, EventNotFound

WRITE_TOOLS = {"create_event", "update_event", "delete_event"}

TOOLS = [
    {"type": "function", "function": {
        "name": "list_events",
        "description": "List calendar events overlapping a time range. With no arguments, lists all events.",
        "parameters": {"type": "object", "properties": {
            "start": {"type": "string", "description": "Range start, ISO 'YYYY-MM-DDTHH:MM' or 'YYYY-MM-DD'. Optional."},
            "end": {"type": "string", "description": "Range end (exclusive), ISO. If only a date is given, that whole day is included. Optional."},
        }, "required": []}}},
    {"type": "function", "function": {
        "name": "create_event",
        "description": "Create a new appointment.",
        "parameters": {"type": "object", "properties": {
            "start": {"type": "string", "description": "Start, ISO 'YYYY-MM-DDTHH:MM'."},
            "duration_minutes": {"type": "integer", "description": "Duration in minutes."},
            "attendee": {"type": "string", "description": "Name of the person the appointment is with."},
            "title": {"type": "string", "description": "Optional title."},
        }, "required": ["start", "duration_minutes", "attendee"]}}},
    {"type": "function", "function": {
        "name": "update_event",
        "description": "Change an existing appointment (e.g. reschedule). Only pass the fields to change.",
        "parameters": {"type": "object", "properties": {
            "event_id": {"type": "string", "description": "Id of the event, as returned by list_events."},
            "start": {"type": "string", "description": "New start, ISO 'YYYY-MM-DDTHH:MM'."},
            "duration_minutes": {"type": "integer", "description": "New duration in minutes."},
            "attendee": {"type": "string", "description": "New attendee name."},
            "title": {"type": "string", "description": "New title."},
        }, "required": ["event_id"]}}},
    {"type": "function", "function": {
        "name": "delete_event",
        "description": "Permanently delete an appointment.",
        "parameters": {"type": "object", "properties": {
            "event_id": {"type": "string", "description": "Id of the event, as returned by list_events."},
        }, "required": ["event_id"]}}},
]

_PY_TYPES = {"string": str, "integer": int}
SPEC = {
    t["function"]["name"]: {
        "props": {k: v["type"] for k, v in t["function"]["parameters"]["properties"].items()},
        "required": t["function"]["parameters"].get("required", []),
    }
    for t in TOOLS
}


@dataclass
class ToolResult:
    text: str
    ok: bool
    error_kind: Optional[str]   # None | malformed | not_found | rejected
    is_write: bool


def parse_dt(s: str, *, end_of_range: bool = False) -> datetime:
    s = s.strip()
    date_only = len(s) == 10
    if s.endswith("Z"):
        s = s[:-1]
    dt = datetime.fromisoformat(s)                       # raises ValueError if unparseable
    dt = dt.replace(tzinfo=None, second=0, microsecond=0)
    if end_of_range and date_only:
        dt += timedelta(days=1)                          # "end = 2026-11-17" includes the whole day
    return dt


class ToolExecutor:
    def __init__(self, calendar: MockCalendar):
        self.cal = calendar

    @staticmethod
    def _res(text: str, ok: bool, kind: Optional[str], is_write: bool) -> ToolResult:
        return ToolResult(text, ok, kind, is_write)

    def _err(self, kind: str, msg: str, is_write: bool) -> ToolResult:
        return self._res(f"ERROR: {msg}", False, kind, is_write)

    def execute(self, call: ToolCall) -> ToolResult:
        name = call.name
        is_write = name in WRITE_TOOLS
        spec = SPEC.get(name)
        if spec is None:
            return self._err("malformed", f"Unknown tool '{name}'. Available tools: {sorted(SPEC)}", is_write)
        if not isinstance(call.arguments, dict):
            return self._err("malformed", f"Arguments of {name} must be an object.", is_write)

        args = {k: v for k, v in call.arguments.items() if v is not None}   # null == not provided
        unknown = sorted(set(args) - set(spec["props"]))
        if unknown:
            return self._err("malformed", f"Unexpected argument(s) for {name}: {unknown}. Allowed: {sorted(spec['props'])}", is_write)
        missing = [r for r in spec["required"] if r not in args]
        if missing:
            return self._err("malformed", f"Missing required argument(s) for {name}: {missing}", is_write)
        for k, v in args.items():
            want = spec["props"][k]
            ok = isinstance(v, _PY_TYPES[want]) and not (want == "integer" and isinstance(v, bool))
            if not ok:
                return self._err("malformed", f"Argument '{k}' of {name} must be {want}, got {type(v).__name__}: {v!r}", is_write)

        try:
            if name == "list_events":
                s = parse_dt(args["start"]) if "start" in args else None
                e = parse_dt(args["end"], end_of_range=True) if "end" in args else None
                evs = self.cal.list_events(s, e)
                return self._res(json.dumps({"events": [x.to_dict() for x in evs]}, ensure_ascii=False), True, None, False)

            if name == "create_event":
                ev = self.cal.create_event(parse_dt(args["start"]), args["duration_minutes"], args["attendee"],
                                           title=args.get("title", ""))
                return self._res(json.dumps({"status": "created", "event": ev.to_dict()}, ensure_ascii=False), True, None, True)

            if name == "update_event":
                fields = {}
                if "start" in args:
                    fields["start"] = parse_dt(args["start"])
                for k in ("duration_minutes", "attendee", "title"):
                    if k in args:
                        fields[k] = args[k]
                ev = self.cal.update_event(args["event_id"], **fields)
                return self._res(json.dumps({"status": "updated", "event": ev.to_dict()}, ensure_ascii=False), True, None, True)

            if name == "delete_event":
                ev = self.cal.delete_event(args["event_id"])
                return self._res(json.dumps({"status": "deleted", "event": ev.to_dict()}, ensure_ascii=False), True, None, True)

        except EventNotFound as ex:
            return self._err("not_found", str(ex), is_write)
        except (TypeError, ValueError) as ex:
            return self._err("malformed", f"Invalid arguments for {name}: {ex}", is_write)

        return self._err("malformed", f"Unhandled tool '{name}'", is_write)   # unreachable
