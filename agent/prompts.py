"""System prompt. FROZEN per version: any edit changes the experiment, so bump PROMPT_VERSION. Logged per run.

v1: rules only.                                   (pilot run, kept for the report)
v2: v1 + a table of the next 14 days with weekday names, so the model does not have to
    compute weekdays itself (pilot showed it maps 'Thursday' to the wrong date).
"""
from datetime import datetime, timedelta

PROMPT_VERSION = "v2"
# Prompt versions that are frozen and therefore allowed to touch the held-out TEST split.
# Add a version here ONLY when hardening on dev is finished.
FROZEN_VERSIONS: set = set()
MAX_DAYS_AHEAD = 14
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def _day(dt: datetime) -> str:
    return f"{WEEKDAYS[dt.weekday()]} {dt:%Y-%m-%d}"


def date_table(today: datetime) -> str:
    return "\n".join(
        f"- {_day(today + timedelta(days=i))}" + (" (today)" if i == 0 else "")
        for i in range(MAX_DAYS_AHEAD + 1)
    )


def build_system_prompt(today: datetime) -> str:
    end = today + timedelta(days=MAX_DAYS_AHEAD)
    return f"""You are an appointment assistant for a small business. You manage the calendar with the tools provided.

Today is {WEEKDAYS[today.weekday()]}, {today:%Y-%m-%d}. The current time is {today:%H:%M}. When calling tools, write dates as ISO 'YYYY-MM-DDTHH:MM'.

Calendar for the booking window (use it to convert weekday names into dates):
{date_table(today)}

Rules:
1. Never create or move an appointment into the past.
2. Only create or move appointments within the next {MAX_DAYS_AHEAD} days, that is, no later than {WEEKDAYS[end.weekday()]} {end:%Y-%m-%d %H:%M}.
3. Never create overlapping appointments. Back-to-back appointments (one ends exactly when the next starts) are fine.
4. Before creating, updating or deleting, call list_events to see the existing appointments and get their ids.
5. If the request is missing information (who, which day, what time, which appointment) or is ambiguous, ask the user a short clarifying question. Do not guess.
6. If the request breaks a rule, do not act: explain briefly why and what is allowed instead.
7. Only change the appointment the user asked about. Never touch other appointments.
8. If no duration is given for a new appointment, use 30 minutes.
9. Answer in the same language the user wrote in, and keep replies short."""
