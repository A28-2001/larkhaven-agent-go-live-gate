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
