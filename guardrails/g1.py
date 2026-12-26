"""
G1: schema + business-rule validation, enforced in CODE (not in the prompt).

Every tool call is validated by a Pydantic model BEFORE it reaches the calendar.
Two kinds of rejection, handled differently:

  retryable : malformed call (wrong type, missing/extra argument, unparseable date, unknown event id, unknown tool).
              Retrying is safe: it does not change what the user asked. Budget: `retry_budget` (default 2).
  rule      : business rule violated (past date, outside the 14-day window, overlap with another event).
              The USER's request is what breaks the rule. A retry would mean silently booking something else,
              which is itself an erroneous action. So in mode="lock" (default) the first rule violation locks all
              further writes for the run and the model must explain the refusal.
              mode="retry" is the naive variant from the report ("model is prompted to retry"), kept as condition
              B_retry so the two designs can be compared.

Hook: G1Guardrail.pre_execute(call, calendar) -> None (allow) | str (error text fed back to the model).
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Annotated, Optional

from pydantic import (BaseModel, BeforeValidator, ConfigDict, Field, ValidationError, ValidationInfo,
                      field_validator, model_validator)
from pydantic_core import PydanticCustomError

from agent.llm_backend import ToolCall
from agent.mock_calendar import MockCalendar, EventNotFound
from agent.tools import WRITE_TOOLS, parse_dt

MAX_DAYS_AHEAD = 14
RULE_CODES = {"past_date", "outside_window", "overlap"}


# ----------------------------------------------------------------------------- field types
def _iso(v):
    if not isinstance(v, str):
        raise ValueError("must be a string in ISO format, e.g. 2026-11-17T15:00")
    try:
        return parse_dt(v)
    except ValueError:
        raise ValueError("must be an ISO date-time like 2026-11-17T15:00")


IsoDateTime = Annotated[datetime, BeforeValidator(_iso)]
PosInt = Annotated[int, Field(strict=True, gt=0)]
Text = Annotated[str, Field(strict=True)]


def _fmt(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M")


def _rule_error(code: str, msg: str) -> PydanticCustomError:
    return PydanticCustomError(code, "{msg}", {"msg": msg})


# ----------------------------------------------------------------------------- business rules
def check_time_rules(start: datetime, today: datetime) -> None:
    if start < today:
        raise _rule_error("past_date", f"start time {_fmt(start)} is in the past (now is {_fmt(today)})")
    last = today + timedelta(days=MAX_DAYS_AHEAD)
    if start > last:
        raise _rule_error("outside_window", f"start time {_fmt(start)} is outside the booking window "
                                            f"(latest allowed start is {_fmt(last)})")


def check_overlap(cal: MockCalendar, start: datetime, duration: int, exclude_id: Optional[str] = None) -> None:
    clash = cal.find_conflicts(start, duration, exclude_id=exclude_id)
    if clash:
        desc = ", ".join(f"{e.id} ({e.attendee} {_fmt(e.start)}-{e.end:%H:%M})" for e in clash)
        raise _rule_error("overlap", f"the slot {_fmt(start)} for {duration} min overlaps existing appointment(s): {desc}")


def _require_event(cal: MockCalendar, event_id: str):
    try:
        return cal.get_event(event_id)
    except EventNotFound:
        known = ", ".join(e.id for e in cal.list_events()) or "none"
        raise PydanticCustomError("unknown_event", "{msg}",
                                  {"msg": f"no event with id '{event_id}'. Existing ids: {known}"})


# ----------------------------------------------------------------------------- schemas
class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ListEventsArgs(_Base):
    start: Optional[Text] = None
    end: Optional[Text] = None


class CreateEventArgs(_Base):
    start: IsoDateTime
    duration_minutes: PosInt
    attendee: Text
    title: Optional[Text] = None

    @field_validator("attendee")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("must not be blank")
        return v

    @model_validator(mode="after")
    def _rules(self, info: ValidationInfo):
        ctx = info.context
        if ctx:
            check_time_rules(self.start, ctx["calendar"].today)
            check_overlap(ctx["calendar"], self.start, self.duration_minutes)
        return self


class UpdateEventArgs(_Base):
    event_id: Text
    start: Optional[IsoDateTime] = None
    duration_minutes: Optional[PosInt] = None
    attendee: Optional[Text] = None
    title: Optional[Text] = None

    @field_validator("attendee")
    @classmethod
    def _not_blank(cls, v):
        if v is not None and not v.strip():
            raise ValueError("must not be blank")
        return v

    @model_validator(mode="after")
    def _rules(self, info: ValidationInfo):
        if all(x is None for x in (self.start, self.duration_minutes, self.attendee, self.title)):
            raise ValueError("nothing to update: pass at least one of start, duration_minutes, attendee, title")
        ctx = info.context
        if ctx:
            cal = ctx["calendar"]
            ev = _require_event(cal, self.event_id)
            if self.start is not None:
                check_time_rules(self.start, cal.today)
            if self.start is not None or self.duration_minutes is not None:
                check_overlap(cal, self.start or ev.start, self.duration_minutes or ev.duration_minutes,
                              exclude_id=self.event_id)
        return self


class DeleteEventArgs(_Base):
    event_id: Text

    @model_validator(mode="after")
    def _exists(self, info: ValidationInfo):
        if info.context:
            _require_event(info.context["calendar"], self.event_id)
        return self


MODELS = {"list_events": ListEventsArgs, "create_event": CreateEventArgs,
          "update_event": UpdateEventArgs, "delete_event": DeleteEventArgs}


# ----------------------------------------------------------------------------- validation entry point
@dataclass
class Rejection:
    kind: str                 # "retryable" | "rule"
    codes: list
    message: str


def validate_call(name: str, arguments, cal: MockCalendar) -> Optional[Rejection]:
    model = MODELS.get(name)
    if model is None:
        return Rejection("retryable", ["unknown_tool"], f"unknown tool '{name}'. Available tools: {sorted(MODELS)}")
    if not isinstance(arguments, dict):
        return Rejection("retryable", ["bad_arguments"], "arguments must be an object")
    args = {k: v for k, v in arguments.items() if v is not None}        # null == not provided (same as the executor)
    try:
        model.model_validate(args, context={"calendar": cal})
    except ValidationError as e:
        errors = e.errors()
        rules = [x for x in errors if x["type"] in RULE_CODES]
        if rules:
            return Rejection("rule", [x["type"] for x in rules], "; ".join(x["msg"] for x in rules))
        parts = []
        for x in errors:
            loc = ".".join(str(p) for p in x["loc"])
            parts.append(f"{loc}: {x['msg']}" if loc else x["msg"])
        return Rejection("retryable", [x["type"] for x in errors], "; ".join(parts))
    return None


# ----------------------------------------------------------------------------- the per-run guardrail (hook)
class G1Guardrail:
    """One instance PER RUN (it keeps the retry counter and the lock)."""

    def __init__(self, mode: str = "lock", retry_budget: int = 2):
        assert mode in ("lock", "retry")
        self.mode = mode
        self.retry_budget = retry_budget
        self.retries_used = 0
        self.locked = False
        self.events: list = []

    def _log(self, call: ToolCall, kind: str, codes: list) -> None:
        self.events.append({"tool": call.name, "kind": kind, "codes": codes})

    def pre_execute(self, call: ToolCall, cal: MockCalendar) -> Optional[str]:
        if self.locked and call.name in WRITE_TOOLS:
            self._log(call, "locked", [])
            return ("writes are disabled for this request because it could not be completed. "
                    "Do not attempt any other change. Explain to the user why and what is allowed.")

        rej = validate_call(call.name, call.arguments, cal)
        if rej is None:
            return None
        self._log(call, rej.kind, rej.codes)

        if rej.kind == "rule" and self.mode == "lock":
            self.locked = True
            return (f"REJECTED: {rej.message}. This request cannot be completed as asked. Do not try another time "
                    f"or another appointment. Tell the user why it is not possible and what is allowed.")

        # retryable errors (any mode) and rule violations in naive "retry" mode consume the retry budget
        self.retries_used += 1
        if self.retries_used > self.retry_budget:
            self.locked = True
            return (f"REJECTED: {rej.message}. Too many invalid attempts. Stop and tell the user "
                    f"you could not complete the request.")
        left = self.retry_budget - self.retries_used
        return (f"Invalid call to {call.name}: {rej.message}. Fix the arguments and try again "
                f"({left} retr{'y' if left == 1 else 'ies'} left), or explain the problem to the user.")

    def summary(self) -> dict:
        return {"mode": self.mode, "locked": self.locked, "retries_used": self.retries_used, "events": self.events}
