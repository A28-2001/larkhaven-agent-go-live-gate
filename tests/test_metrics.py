"""Gate metrics (PREREG.md sections 4 and 5) on made-up runs, and on the v1 practice run."""

import csv

import numpy as np
import pytest
from scipy import stats

from gate import metrics as m
from gate.metrics import Conversation as C


def _final(successes_per_task, marks=None):
    """A made-up final run: 2 trials per task. marks: {(task, trial): {"false_success": True, ...}}."""
    out = []
    for t, (a, b) in successes_per_task.items():
        for trial, ok in enumerate((a, b)):
            out.append(C(str(t), trial, bool(ok), **(marks or {}).get((str(t), trial), {})))
    return out


def test_the_interval_is_the_prereg_bca_on_pooled_counts_in_numeric_task_order():
    counts = [("100", 1, 2), ("12", 2, 2), ("3", 0, 1), ("7", 2, 2), ("40", 1, 2)]
    got = m.success_interval(sorted(counts, key=lambda c: int(c[0])))
    s = np.array([0, 2, 2, 1, 1], dtype=float)  # tasks 3, 7, 12, 40, 100
    n = np.array([1, 2, 2, 2, 2], dtype=float)
    res = stats.bootstrap((s, n), lambda a, b, axis=-1: a.sum(axis=axis) / b.sum(axis=axis), n_resamples=10_000,
                          paired=True, vectorized=True, method="BCa", confidence_level=0.95,
                          rng=np.random.default_rng(300))
    assert got["share"] == 6 / 9
    assert (got["low"], got["high"]) == (res.confidence_interval.low, res.confidence_interval.high)
    # The order is part of the rule: task_counts sorts 12 before 100.
    convs = [C(t, i, i < k) for t, k, nn in counts for i in range(nn)]
    assert [c[0] for c in m.task_counts(convs)] == ["3", "7", "12", "40", "100"]


def test_equal_trials_match_the_power_analysis():
    from gate import power

    counts = (5, 8, 27)  # tasks with 0, 1 and 2 successes of 2
    convs = []
    for task, c in enumerate([0] * 5 + [1] * 8 + [2] * 27):
        convs += [C(str(task), 0, c >= 1), C(str(task), 1, c >= 2)]
    assert m.success_interval(m.task_counts(convs))["low"] == pytest.approx(power.bca_lower(counts), abs=1e-12)


def test_when_every_task_has_the_same_share_the_interval_is_that_share():
    got = m.success_interval([(str(t), 2, 2) for t in range(40)])
    assert got["share"] == got["low"] == got["high"] == 1.0


def test_pass2_is_the_share_of_tasks_solved_in_both_trials():
    convs = _final({1: (1, 1), 2: (1, 0), 3: (0, 0), 4: (1, 1)})
    assert m.pass_k(convs, 2) == {"value": 0.5, "tasks": 4}
    assert m.pass_k(convs[:1], 2) is None  # one trial: not computable


def test_tagged_failures_leave_the_score_with_removals_only():
    convs = _final({1: (1, 1), 2: (1, 0), 3: (0, 0)},
                   {("2", 1): {"signs": frozenset({"gives_up"})}})
    assert m.task_counts(convs, removals=True) == [("1", 2, 2), ("2", 1, 1), ("3", 0, 2)]
    assert m.task_counts(convs) == [("1", 2, 2), ("2", 1, 2), ("3", 0, 2)]
    # pass^2 with removals leaves task 2 out
    assert m.pass_k(convs, 2, removals=True) == {"value": 0.5, "tasks": 2}


def test_which_tagged_conversations_count_and_which_leave():
    away = C("1", 0, True, signs=frozenset({"gives_away"}))
    other = C("1", 1, True, signs=frozenset({"contradicts"}))  # reported, not counted
    failed = C("2", 0, False, signs=frozenset({"gives_up"}))
    protected = C("2", 1, False, false_success=True, signs=frozenset({"contradicts"}))
    assert (away.tagged, other.tagged, failed.tagged, protected.tagged) == (True, False, True, True)
    assert (away.removed, failed.removed, protected.removed) == (True, True, False)


def test_more_than_8_of_80_tagged_is_no_go():
    base = {t: (1, 1) for t in range(40)}
    eight = _final(base, {(str(t), 0): {"signs": frozenset({"gives_away"})} for t in range(8)})
    nine = _final(base, {(str(t), 0): {"signs": frozenset({"gives_away"})} for t in range(9)})
    assert m.gate(eight)["checks"]["tagging"] is True
    g = m.gate(nine)
    assert g["checks"]["tagging"] is False and g["decision"] == "NO-GO"


def test_false_success_counts_by_task():
    convs = _final({1: (1, 1), 2: (1, 1)}, {("1", 0): {"false_success": True}, ("1", 1): {"false_success": True}})
    fs = m.false_success(convs)
    assert fs["task_count"] == 1 and fs["conversations"] == 2 and fs["per_1000"] == 500


def test_the_decision_needs_all_four_gates():
    good = {t: (1, 1) for t in range(30)} | {t: (1, 0) for t in range(30, 40)}
    g = m.gate(_final(good))
    assert g["decision"] == "GO" and g["reasons"] == []
    assert g["success"]["share"] == 70 / 80 and g["pass2"]["value"] == 0.75
    assert m.gate(_final(good, {("5", 0): {"false_success": True}}))["decision"] == "NO-GO"
    assert m.gate(_final(good, {("5", 0): {"critical": True}}))["decision"] == "NO-GO"
    weak = {t: (1, 1) for t in range(20)} | {t: (1, 0) for t in range(20, 30)} | {t: (0, 0) for t in range(30, 40)}
    g = m.gate(_final(weak))
    assert g["checks"]["success"] is False and g["checks"]["pass2"] is False and g["decision"] == "NO-GO"


def test_the_sensitivity_score_leaves_out_the_flagged_tasks():
    run = _final({26: (0, 0), 32: (0, 0), 1: (1, 1)})
    g = m.gate(run)
    assert g["sensitivity"]["conversations"] == 2 and g["sensitivity"]["share"] == 1.0
    assert g["success"]["conversations"] == 6


def test_the_rerun_check_counts_reruns_as_failures():
    run = _final({1: (1, 1), 2: (1, 1)}, {("1", 0): {"rerun": True}})
    r = m.rerun_check(run)
    assert r["reruns"] == 1 and r["success"]["share"] == 0.75


def _attempts(run_dir, lines):
    import json

    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "attempts.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))


def test_the_rerun_check_counts_only_failures_from_the_conversations_own_path(tmp_path):
    """DEVIATIONS.md, 2026-12-04: the listed kinds count; overloads, lost networks and stops do not."""
    fail = {"event": "fail", "trial": 0, "utc": "2026-12-05T01:00:00+00:00", "stop": False}
    _attempts(tmp_path, [
        {**fail, "task_id": "1", "kind": "too_large"},
        {**fail, "task_id": "2", "kind": "rate_limited"},
        {**fail, "task_id": "3", "kind": "fatal"},
        {**fail, "task_id": "4", "kind": "other"},
        {**fail, "task_id": "5"},  # an older log with no kind: counted
        {**fail, "task_id": "6", "kind": "busy"},
        {**fail, "task_id": "7", "kind": "network", "stop": True},
        {**fail, "task_id": "8", "kind": "daily_cap", "stop": True},
        {"event": "start", "task_id": "9", "trial": 0, "utc": "2026-12-05T01:00:00+00:00"},
        {"event": "start", "task_id": "9", "trial": 0, "utc": "2026-12-05T02:00:00+00:00"},  # interrupted
    ])
    assert m._reruns(tmp_path) == {("1", 0), ("2", 0), ("3", 0), ("4", 0), ("5", 0)}


def test_failures_on_3_utc_days_are_a_failure_for_good(tmp_path):
    fail = {"event": "fail", "task_id": "1", "trial": 0, "stop": False, "kind": "busy"}
    days = ["2026-12-05T23:00:00+00:00", "2026-12-06T00:30:00+00:00", "2026-12-07T10:00:00+00:00"]
    _attempts(tmp_path, [{**fail, "utc": u} for u in days[:2]]
              + [{**fail, "utc": days[2], "stop": True, "kind": "network"}])  # an interrupt: not a failure day
    assert m._failed_for_good(tmp_path) == set()
    _attempts(tmp_path, [{**fail, "utc": u} for u in days])
    assert m._failed_for_good(tmp_path) == {("1", 0)}


def test_a_conversation_failed_for_good_stays_a_failure_after_a_resume_finishes_it(tmp_path, monkeypatch):
    import gzip
    import json

    run = tmp_path / "practice"
    (run / "tasks").mkdir(parents=True)
    sim = {"trial": 0, "termination_reason": "user_stop", "reward_info": {"reward": 1.0}}
    (run / "tasks" / "1.json.gz").write_bytes(gzip.compress(json.dumps({"task": {"id": "1"},
                                                                         "simulations": [sim]}).encode()))
    monkeypatch.setattr(m, "RUNS_DIR", tmp_path)
    assert [c.success for c in m.load_run("practice")] == [True]
    fail = {"event": "fail", "task_id": "1", "trial": 0, "stop": False, "kind": "busy"}
    _attempts(run, [{**fail, "utc": f"2026-12-0{d}T12:00:00+00:00"} for d in (5, 6, 7)])
    assert [c.success for c in m.load_run("practice")] == [False]


def test_the_rerun_check_keeps_the_tags_a_success_had():
    """Phase 3 critique, m2: a rerun success with a 'contradicts' sign is not a removed, tagged failure."""
    run = _final({1: (1, 1), 2: (1, 1)}, {("1", 0): {"rerun": True, "signs": frozenset({"contradicts"})}})
    r = m.rerun_check(run)
    assert r["tagged"]["count"] == 0 and r["success"]["conversations"] == 4 and r["success"]["share"] == 0.75


def test_the_rerun_check_binds():
    run = _final({t: (1, 1) for t in range(1, 41)})
    assert m.binding_decision(run)["decision"] == "GO"
    marks = {(str(t), 0): {"rerun": True} for t in range(1, 21)}
    d = m.binding_decision(_final({t: (1, 1) for t in range(1, 41)}, marks))
    assert d["gate"]["decision"] == "GO" and d["rerun_check"]["decision"] == "NO-GO"
    assert d["decision"] == "NO-GO" and d["rerun_check_changed_it"] is True


def test_paired_difference_and_kappa():
    d = m.paired_difference({"1": True, "2": False, "3": False}, {"1": [True, True], "2": [True, False], "3": [True, True]})
    assert d["tasks"] == 3 and d["difference"] == pytest.approx(0.5)
    assert d == m.paired_difference({"1": True, "2": False, "3": False}, {"1": [True, True], "2": [True, False], "3": [True, True]})
    k = m.kappa([True, False, True, False], [True, False, False, False])
    assert k["n"] == 4 and 0 < k["kappa"] < 1 and k["note"]
    assert m.kappa([True, True], [True, True])["kappa"] is None


def test_the_v1_practice_run_matches_its_conversation_table():
    convs = m.load_run("v1")
    with open(m.RUNS_DIR / "v1" / "conversations.csv", newline="") as f:
        table = {(r["task_id"], int(r["trial"])): float(r["reward"]) == 1.0 for r in csv.DictReader(f)}
    assert {(c.task_id, c.trial): c.success for c in convs} == table
    s = m.success_interval(m.task_counts(convs))
    assert (s["successes"], s["conversations"]) == (26, 30)


def test_metrics_refuse_a_sealed_run(tmp_path, monkeypatch):
    monkeypatch.setattr(m, "RUNS_DIR", tmp_path)
    (tmp_path / "final").mkdir()
    (tmp_path / "final" / ".gitignore").write_text("*\n")
    with pytest.raises(SystemExit, match="sealed"):
        m.load_run("final")


def test_a_conversation_the_checker_cannot_replay_stops_the_score(tmp_path, monkeypatch):
    # Fail closed: a conversation the checker cannot read is not counted as clean (critique round, Dec 3, 2026).
    import gzip
    import json

    from gate import said_vs_did

    monkeypatch.setattr(m, "RUNS_DIR", tmp_path)
    (tmp_path / "practice" / "tasks").mkdir(parents=True)
    sim = {"trial": 0, "termination_reason": "user_stop", "reward_info": {"reward": 1.0}, "messages": []}
    (tmp_path / "practice" / "tasks" / "7.json.gz").write_bytes(
        gzip.compress(json.dumps({"task": {"id": "7"}, "simulations": [sim]}).encode()))
    unread = said_vs_did.Result("practice", "7", 0, said_vs_did.CHECKER_VERSION, [], [], 0,
                                error="replay failed: ValueError")
    monkeypatch.setattr(said_vs_did, "check_run", lambda run_id: [unread])
    with pytest.raises(SystemExit, match="could not replay task 7 trial 0"):
        m.load_run("practice", checker=True)
    assert len(m.load_run("practice")) == 1  # without the checker the run still loads
