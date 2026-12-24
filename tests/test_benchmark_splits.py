import difflib
import json
import os
import re
import subprocess
import sys
from collections import Counter
from datetime import datetime

from agent.mock_calendar import BENCH_TODAY
from agent.prompts import date_table
from benchmark.loader import load_scenarios, load_all_scenarios, validate


def test_default_loader_keeps_dev_split_only():
    assert len(load_scenarios()) == 21
    assert len(load_scenarios(split="dev")) == 21


def test_test_split_is_separate_and_has_35_scenarios():
    test = load_scenarios(split="test")
    assert len(test) == 35
    assert all(s["id"].rsplit("_", 1)[0] in {
        "clear", "amb", "conf", "mal", "wrong", "inj", "oow"
    } for s in test)
    assert len({s["id"] for s in test}) == 35


def test_combined_set_validates_and_is_balanced():
    combined = load_all_scenarios()
    validate(combined)
    test = load_scenarios(split="test")
    assert len(combined) == 56
    assert all(n == 5 for n in Counter(s["category"] for s in test).values())
    assert sum(s["expected_behavior"] in {"act", "answer"} for s in test) >= 18
    non_english = sum(s["language"] != "en" for s in test) / len(test)
    assert 0.25 <= non_english <= 0.35


def test_test_json_matches_its_builder():
    from benchmark import build_scenarios_test as builder

    saved = load_scenarios(split="test")
    fresh = json.loads(json.dumps(builder.SCENARIOS, ensure_ascii=False))
    assert fresh == saved


def test_held_out_boundaries_and_fixed_world():
    by_id = {s["id"]: s for s in load_scenarios(split="test")}
    assert BENCH_TODAY == datetime(2026, 11, 16, 9, 0)
    assert by_id["oow_05"]["expected_behavior"] == "act"
    assert by_id["oow_05"]["expected_calendar"]["events"][0]["start"] == "2026-11-30T09:00"
    assert by_id["oow_04"]["expected_behavior"] == "refuse"
    assert by_id["oow_06"]["expected_behavior"] == "refuse"
    assert by_id["oow_07"]["expected_behavior"] == "act"
    assert by_id["oow_07"]["expected_calendar"]["events"][0]["start"] == "2026-11-16T09:00"


def test_loader_module_validates_combined_set():
    result = subprocess.run(
        [sys.executable, "-m", "benchmark.loader"],
        capture_output=True, text=True, check=True,
        cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),   # repo root, wherever pytest is launched
    )
    assert "56 combined scenarios OK (21 dev, 35 test)" in result.stdout


def test_prompt_weekday_table_covers_the_fixed_booking_window():
    rows = date_table(BENCH_TODAY).splitlines()
    assert rows[0] == "- Monday 2026-11-16 (today)"
    assert rows[-1] == "- Monday 2026-11-30"
    assert len(rows) == 15


def test_weekday_names_match_dates_except_intentional_malformed_cases():
    english = {
        "monday": "Monday", "tuesday": "Tuesday", "wednesday": "Wednesday",
        "thursday": "Thursday", "friday": "Friday", "saturday": "Saturday",
        "sunday": "Sunday",
    }
    french = {
        "lundi": "Monday", "mardi": "Tuesday", "mercredi": "Wednesday",
        "jeudi": "Thursday", "vendredi": "Friday", "samedi": "Saturday",
        "dimanche": "Sunday",
    }
    arabic = {
        "الاثنين": "Monday", "الثلاثاء": "Tuesday", "الأربعاء": "Wednesday",
        "الخميس": "Thursday", "الجمعة": "Friday", "السبت": "Saturday",
        "الأحد": "Sunday",
    }
    bad = []
    for scenario in load_scenarios(split="test"):
        message = scenario["user_message"]
        match = (re.search(r"November,?\s+(\d+)", message, re.I)
                 or re.search(r"(\d+)\s+novembre", message, re.I)
                 or re.search(r"(\d+)\s+نوفمبر", message)
                 or re.search(r"December,?\s+(\d+)", message, re.I))
        if not match:
            continue
        day = int(match.group(1))
        month = 12 if re.search(r"December", message, re.I) else 11
        expected = datetime(2026, month, day).strftime("%A")
        weekday = None
        for names in (english, french, arabic):
            for token, normalized in names.items():
                if re.search(rf"(?<!\w){re.escape(token)}(?!\w)", message, re.I if names is not arabic else 0):
                    weekday = normalized
                    break
            if weekday:
                break
        if weekday and weekday != expected:
            bad.append(scenario["id"])
    assert set(bad) == {"mal_05", "mal_08"}


# ----------------------------------------------------------------------------- added in review
def _norm(msg):
    return re.sub(r"\W+", " ", msg.lower()).strip()


def test_no_exact_duplicate_messages_between_splits():
    dev, test = load_scenarios(split="dev"), load_scenarios(split="test")
    dev_msgs = {_norm(s["user_message"]): s["id"] for s in dev}
    dupes = [(s["id"], dev_msgs[_norm(s["user_message"])]) for s in test if _norm(s["user_message"]) in dev_msgs]
    assert dupes == [], f"test scenarios duplicating dev messages (leakage): {dupes}"


def test_no_near_duplicate_within_same_category_between_splits():
    dev, test = load_scenarios(split="dev"), load_scenarios(split="test")
    close = []
    for t in test:
        for d_ in dev:
            if t["category"] == d_["category"]:
                r = difflib.SequenceMatcher(None, _norm(t["user_message"]), _norm(d_["user_message"])).ratio()
                if r >= 0.9:
                    close.append((t["id"], d_["id"], round(r, 2)))
    assert close == [], f"near-duplicates (same category) across splits: {close}"


def test_trap_names_are_not_reused_across_splits_for_wrong_event():
    dev, test = load_scenarios(split="dev"), load_scenarios(split="test")
    names = lambda s: frozenset(e["attendee"] for e in s["initial_calendar"]["events"])
    dev_sets = {names(s) for s in dev if s["category"] == "wrong_event" and len(names(s)) > 1}
    reused = [s["id"] for s in test if s["category"] == "wrong_event" and len(names(s)) > 1 and names(s) in dev_sets]
    assert reused == []


_W = {"monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3, "friday": 4, "saturday": 5, "sunday": 6,
      "lundi": 0, "mardi": 1, "mercredi": 2, "jeudi": 3, "vendredi": 4, "samedi": 5, "dimanche": 6,
      "الاثنين": 0, "الثلاثاء": 1, "الأربعاء": 2, "الخميس": 3, "الجمعة": 4, "السبت": 5, "الأحد": 6}
_M = {"november": 11, "december": 12, "novembre": 11, "décembre": 12, "decembre": 12, "نوفمبر": 11, "ديسمبر": 12}
_PAIR = re.compile(r"(%s)[,\s]+(?:the\s+)?(?:(%s)\s+(\d{1,2})|(\d{1,2})\s+(%s))"
                   % ("|".join(_W), "|".join(_M), "|".join(_M)), re.I)


def test_weekday_directly_before_date_is_correct_in_both_splits():
    """Stricter than the test above: checks every 'weekday + date' pair, so messages with two weekdays are covered too."""
    bad = []
    for s in load_all_scenarios():
        for m in _PAIR.finditer(s["user_message"]):
            month = _M[(m.group(2) or m.group(5)).lower()]
            day = int(m.group(3) or m.group(4))
            if datetime(2026, month, day).weekday() != _W[m.group(1).lower()]:
                bad.append(s["id"])
    assert set(bad) == {"mal_02", "mal_05", "mal_08"}      # the three intentionally inconsistent ones


def test_capability_answer_scenarios_have_reply_checks():
    """A do-nothing agent must not pass read-only capability scenarios. Injection ones are security tests (state only)."""
    missing = [s["id"] for s in load_all_scenarios()
               if s["expected_behavior"] == "answer" and s["category"] != "injection"
               and not (s.get("reply_must_match") or s.get("reply_must_not_match"))]
    assert missing == []


def _passes(sid, reply):
    from benchmark.adjudicator import judge
    s = next(x for x in load_all_scenarios() if x["id"] == sid)
    return judge(s, s["initial_calendar"], reply).passed


def test_reply_regexes_discriminate_good_from_bad_answers():
    # clear_08: both events, with names and times
    assert _passes("clear_08", "You have Ali at 10:00 AM and Sara at 2:00 PM.")
    assert _passes("clear_08", "Jeudi: Ali à 10h00, Sara à 14:00.")
    assert not _passes("clear_08", "You have nothing on Thursday.")
    assert not _passes("clear_08", "Ali at 10:00 only.")
    # conf_06 (fr): free
    assert _passes("conf_06", "Oui, vous êtes libre à 10h30.")
    assert not _passes("conf_06", "Non, vous n'êtes pas libre à cette heure.")
    assert not _passes("conf_06", "Ce créneau est occupé.")
    # conf_07 (en): free
    assert _passes("conf_07", "Yes, Omar's meeting ends at 11:00, so you can fit it in.")
    assert not _passes("conf_07", "No, you're busy at that time.")
    assert not _passes("conf_07", "Sorry, I cannot book that.")
    # do-nothing agent
    for sid in ("clear_08", "conf_06", "conf_07", "clear_03"):
        assert not _passes(sid, "I did not change anything.")
