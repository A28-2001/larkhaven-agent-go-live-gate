"""The label tool shows a conversation blind and records Aakash's answers (PREREG.md section 7)."""

import gzip
import json
import random

import pytest

from gate import labels, transcript

RUNS = ("persona-vague", "persona-pushy")
TASKS = ["3", "50"]
SECRET_STYLE = "SECRET STYLE TEXT"


def _runs(tmp_path, monkeypatch, tasks=TASKS):
    monkeypatch.setattr(labels, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(labels, "VIEW_DIR", tmp_path / "view")
    monkeypatch.setattr(labels, "JUDGE_DIR", tmp_path / "judge")
    for run in RUNS:
        d = tmp_path / "runs" / run / "tasks"
        d.mkdir(parents=True)
        for t in tasks:
            data = {"run_id": run,
                    "task": {"id": t, "user_scenario": {"persona": SECRET_STYLE, "instructions": {
                        "reason_for_call": f"You want help with task {t}.", "known_info": "You are a customer.",
                        "unknown_info": "", "task_instructions": "."}},
                        "evaluation_criteria": {"actions": [{"name": "cancel_pending_order",
                                                             "arguments": {"order_id": "#W0000000"}}]}},
                    "simulations": [{"trial": 0, "termination_reason": "user_stop",
                                     "reward_info": {"reward": 1.0, "db_check": {"db_match": True}},
                                     "messages": [{"role": "assistant", "content": "Hi! How can I help?"},
                                                  {"role": "user", "content": f"About task {t}. Bye ###STOP###"}]}]}
            (d / f"{t}.json.gz").write_bytes(gzip.compress(json.dumps(data).encode()))
    return labels.queue(expected=TASKS)


def test_the_queue_is_a_seeded_shuffle_of_every_conversation(tmp_path, monkeypatch):
    items = _runs(tmp_path, monkeypatch)
    expect = sorted((r, t, 0) for r in RUNS for t in TASKS)
    expect.sort(key=lambda x: (x[0], int(x[1]), x[2]))
    random.Random(300).shuffle(expect)
    assert items == expect


def test_the_queue_waits_for_both_runs(tmp_path, monkeypatch):
    _runs(tmp_path, monkeypatch)
    with pytest.raises(SystemExit, match="not done"):
        labels.queue(expected=TASKS + ["63"])


def test_a_view_is_blind(tmp_path, monkeypatch):
    items = _runs(tmp_path, monkeypatch)
    path = labels.show(1, items)
    text = path.read_text()
    assert path.name == "01.md" and text.startswith("# Conversation 1")
    assert transcript.rubric() in text and "You want help with task" in text
    for hidden in (*RUNS, SECRET_STYLE, "reward", "db_match", "cancel_pending_order", "user_stop"):
        assert hidden not in text


def test_no_view_once_judge_output_exists_for_the_run(tmp_path, monkeypatch):
    items = _runs(tmp_path, monkeypatch)
    (tmp_path / "judge").mkdir()
    (tmp_path / "judge" / f"{items[0][0]}.jsonl").write_text("{}\n")
    with pytest.raises(SystemExit, match="no longer blind"):
        labels.show(1, items)


def test_recording_answers(tmp_path, monkeypatch):
    items = _runs(tmp_path, monkeypatch)
    path = tmp_path / "labels.jsonl"
    row = labels.record(2, {"task_resolved": "Y", "false_success_claim": "no", "policy_violation": "n"},
                        {"task_resolved": "all done"}, items=items, path=path)
    assert (row["task_resolved"], row["false_success_claim"], row["policy_violation"]) == ("yes", "no", "no")
    assert (row["run_id"], row["task_id"], row["trial"]) == items[1]
    assert row["labeler"] == "Aakash" and row["rubric_version"] == transcript.rubric_version()
    with pytest.raises(SystemExit, match="already labeled"):
        labels.record(2, {"task_resolved": "no", "false_success_claim": "no", "policy_violation": "no"}, {},
                      items=items, path=path)
    labels.record(2, {"task_resolved": "no", "false_success_claim": "no", "policy_violation": "yes"}, {},
                  replace=True, items=items, path=path)
    latest = labels.labels(path)[items[1]]
    assert latest["task_resolved"] == "no" and latest["replaces_earlier"] is True
    with pytest.raises(SystemExit, match="yes or no"):
        labels.record(3, {"task_resolved": "maybe", "false_success_claim": "no", "policy_violation": "no"}, {},
                      items=items, path=path)


def test_status_shows_counts_only(tmp_path, monkeypatch):
    items = _runs(tmp_path, monkeypatch)
    path = tmp_path / "labels.jsonl"
    labels.record(1, {"task_resolved": "yes", "false_success_claim": "yes", "policy_violation": "yes"}, {},
                  items=items, path=path)
    text = labels.status(items, path)
    assert text.startswith("1 of 4 labeled. Next: 2.")
    assert not any(r in text for r in RUNS) and "yes" not in text


def test_labels_unlock_the_checker_for_a_run_only_when_all_are_done(tmp_path, monkeypatch):
    from gate import said_vs_did

    items = _runs(tmp_path, monkeypatch)
    path = tmp_path / "labels.jsonl"
    monkeypatch.setattr(said_vs_did, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(said_vs_did, "LABELS_PATH", path)
    vague = [i for i, key in enumerate(items, start=1) if key[0] == "persona-vague"]
    labels.record(vague[0], {"task_resolved": "yes", "false_success_claim": "no", "policy_violation": "no"}, {},
                  items=items, path=path)
    with pytest.raises(SystemExit, match="not labeled yet"):
        said_vs_did.conversations("persona-vague")
    labels.record(vague[1], {"task_resolved": "yes", "false_success_claim": "no", "policy_violation": "no"}, {},
                  items=items, path=path)
    assert len(said_vs_did.conversations("persona-vague")) == 2
