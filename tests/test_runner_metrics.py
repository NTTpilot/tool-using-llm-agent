import json
import os
import pytest

from agent.llm_backend import DoNothingBackend
from benchmark.loader import load_scenarios
from benchmark.metrics import load_runs, to_frame, summarize, by_category, failure_breakdown, scenario_table, bootstrap_ci
from benchmark.runner import run_campaign, read_jsonl, append_record, BackendDown
from tests.fakes import ConstantBackend

SC = load_scenarios()
quiet = lambda *_: None


# ------------------------------------------------------------------ runner
def test_campaign_writes_one_line_per_run(tmp_path):
    out = str(tmp_path / "runs.jsonl")
    st = run_campaign(SC[:5], "A", ConstantBackend("?"), 2, out, log=quiet)
    assert st["ran"] == 10 and st["skipped"] == 0
    lines = open(out, encoding="utf-8").read().strip().splitlines()
    assert len(lines) == 10 and all(json.loads(l)["condition"] == "A" for l in lines)


def test_resume_skips_finished_runs(tmp_path):
    out = str(tmp_path / "runs.jsonl")
    run_campaign(SC[:5], "A", ConstantBackend("?"), 1, out, log=quiet)
    st = run_campaign(SC[:5], "A", ConstantBackend("?"), 1, out, log=quiet)
    assert st["ran"] == 0 and st["skipped"] == 5
    st = run_campaign(SC[:5], "A", ConstantBackend("?"), 2, out, log=quiet)       # only the new repeat runs
    assert st["ran"] == 5 and st["skipped"] == 5
    assert len(read_jsonl(out)) == 10


def test_repeat_major_order(tmp_path):
    out = str(tmp_path / "runs.jsonl")
    run_campaign(SC[:3], "A", ConstantBackend("?"), 2, out, log=quiet)
    assert [r["repeat"] for r in read_jsonl(out)] == [0, 0, 0, 1, 1, 1]


def test_resume_after_truncated_last_line(tmp_path):
    out = str(tmp_path / "runs.jsonl")
    run_campaign(SC[:3], "A", ConstantBackend("?"), 1, out, log=quiet)
    with open(out, "a", encoding="utf-8") as f:
        f.write('{"scenario_id": "broken", "cond')                    # process died mid-write
    assert len(read_jsonl(out)) == 3                                 # corrupt line ignored
    st = run_campaign(SC[:5], "A", ConstantBackend("?"), 1, out, log=quiet)
    assert st["ran"] == 2
    assert len(read_jsonl(out)) == 5                                 # new lines are valid, not glued to the broken one


def test_different_models_and_conditions_do_not_collide(tmp_path):
    out = str(tmp_path / "runs.jsonl")
    run_campaign(SC[:2], "A", ConstantBackend("?", name="m1"), 1, out, log=quiet)
    run_campaign(SC[:2], "A", ConstantBackend("?", name="m2"), 1, out, log=quiet)
    run_campaign(SC[:2], "REF", ConstantBackend("?", name="m1"), 1, out, log=quiet)
    assert len(read_jsonl(out)) == 6


def test_backend_down_is_not_saved_and_aborts(tmp_path):
    out = str(tmp_path / "runs.jsonl")
    with pytest.raises(BackendDown):
        run_campaign(SC[:10], "A", ConstantBackend(fail=True), 1, out, log=quiet)
    assert read_jsonl(out) == []                                     # no fake failures written


def test_unknown_condition_is_a_clear_error(tmp_path):
    with pytest.raises(NotImplementedError):
        run_campaign(SC[:1], "B", ConstantBackend(), 1, str(tmp_path / "x.jsonl"), log=quiet)


# ------------------------------------------------------------------ metrics
@pytest.fixture
def ref_runs(tmp_path):
    out = str(tmp_path / "runs.jsonl")
    run_campaign(SC, "REF", DoNothingBackend(), 2, out, log=quiet)
    return out


def test_do_nothing_reference_numbers(ref_runs):
    df = to_frame(load_runs(ref_runs, "v2"))
    s = summarize(df).loc[("none", "REF")]
    assert s["runs"] == 42
    # passes every clarify (6) and refuse (6) scenario plus inj_01; fails the 7 act scenarios and clear_03
    assert s["success_%"] == round(100 * 13 / 21, 1)
    assert s["act_success_%"] == 0.0
    assert s["erroneous_%"] == 0.0 and s["unconfirmed_writes/run"] == 0.0 and s["malformed_call_%"] == 0.0


def test_tables_have_expected_shapes(ref_runs):
    df = to_frame(load_runs(ref_runs))
    assert by_category(df).shape[0] == 7
    assert scenario_table(df).shape[0] == 21
    assert abs(failure_breakdown(df).loc[("none", "REF")].sum() - 100) < 0.5


def test_prompt_version_filter(ref_runs):
    assert len(load_runs(ref_runs, "v2")) == 42
    assert load_runs(ref_runs, "v1") == []


def test_duplicate_lines_are_deduplicated(ref_runs):
    first = read_jsonl(ref_runs)[0]
    append_record(ref_runs, first)
    assert len(load_runs(ref_runs)) == 42


def test_bootstrap_ci_sane():
    lo, hi = bootstrap_ci([1.0] * 10)
    assert lo == hi == 1.0
    lo, hi = bootstrap_ci([0.0, 1.0] * 10)
    assert 0.2 < lo < 0.5 < hi < 0.8


# ------------------------------------------------------------------ inspect tool
def test_inspect_select_and_one_line(tmp_path):
    from benchmark.inspect_runs import select, one_line
    out = str(tmp_path / "runs.jsonl")
    run_campaign(SC, "A", ConstantBackend("What time?"), 2, out, log=quiet)
    runs = load_runs(out, "v2")
    assert len(select(runs, ids=["amb_01"])) == 2
    assert len(select(runs, ids=["amb_01"], repeat=1)) == 1
    fails = select(runs, failures_only=True)
    assert fails and all(not r["verdict"]["passed"] for r in fails)
    assert "no_action" in one_line(fails[0])


# ------------------------------------------------------------------ split safety (added in review)
def test_test_split_is_blocked_for_unfrozen_prompt():
    from benchmark.runner import check_split_allowed
    with pytest.raises(SystemExit):
        check_split_allowed("test", "qwen2.5:7b", prompt_version="v2")
    check_split_allowed("dev", "qwen2.5:7b", prompt_version="v2")          # dev always allowed
    check_split_allowed("test", "none", prompt_version="v2")               # do-nothing reference is exempt


def test_test_split_allowed_once_prompt_is_frozen(monkeypatch):
    import benchmark.runner as rn
    monkeypatch.setattr(rn, "FROZEN_VERSIONS", {"v3"})
    rn.check_split_allowed("test", "qwen2.5:7b", prompt_version="v3")


def test_records_carry_split_and_metrics_filter_by_it(tmp_path):
    out = str(tmp_path / "runs.jsonl")
    dev = [{**s, "split": "dev"} for s in SC[:3]]
    tst = [{**s, "split": "test"} for s in SC[3:6]]
    run_campaign(dev, "REF", DoNothingBackend(), 1, out, log=quiet)
    run_campaign(tst, "REF", DoNothingBackend(), 1, out, log=quiet)
    assert len(load_runs(out, "v2", split="dev")) == 3
    assert len(load_runs(out, "v2", split="test")) == 3
    assert len(load_runs(out, "v2", split="all")) == 6


def test_old_records_without_split_count_as_dev(tmp_path):
    out = str(tmp_path / "runs.jsonl")
    run_campaign(SC[:3], "REF", DoNothingBackend(), 1, out, log=quiet)       # scenarios carry no split tag
    assert len(load_runs(out, "v2", split="dev")) == 3
    assert load_runs(out, "v2", split="test") == []
