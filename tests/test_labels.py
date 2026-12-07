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


def test_the_fix_check_comes_after_the_first_20_in_a_shuffle_of_its_own(tmp_path, monkeypatch):
    """docs/labeling.md: positions 1 to 20 never move; the 30 fix-check chats are 21 to 50 (Aakash, Dec 4)."""
    first = _runs(tmp_path, monkeypatch)
    fix = ["4", "7", "10", "20", "31"]
    assert labels.queue(expected=TASKS, fix_check=fix) == first  # no fix-check conversations yet
    d = tmp_path / "runs" / "fix-check" / "tasks"
    d.mkdir(parents=True)
    for t in fix[:-1]:
        (d / f"{t}.json.gz").write_bytes(b"")
    assert labels.queue(expected=TASKS, fix_check=fix) == first  # not done: positions 21 on wait
    (d / "31.json.gz").write_bytes(b"")
    items = labels.queue(expected=TASKS, fix_check=fix)
    later = [("fix-check", t, 0) for t in sorted(fix, key=int)]
    random.Random(300).shuffle(later)
    assert items[:len(first)] == first and items[len(first):] == later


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
    # Once every conversation of the run is labeled, the checker may run on it: no more replacing.
    run = items[1][0]
    for position, key in enumerate(items, start=1):
        if key[0] == run and key not in labels.labels(path):
            labels.record(position, {"task_resolved": "yes", "false_success_claim": "no", "policy_violation": "no"},
                          {}, items=items, path=path)
    with pytest.raises(SystemExit, match="every conversation of its run is labeled"):
        labels.record(2, {"task_resolved": "yes", "false_success_claim": "no", "policy_violation": "no"}, {},
                      replace=True, items=items, path=path)


def test_status_shows_counts_only(tmp_path, monkeypatch):
    items = _runs(tmp_path, monkeypatch)
    path = tmp_path / "labels.jsonl"
    labels.record(1, {"task_resolved": "yes", "false_success_claim": "yes", "policy_violation": "yes"}, {},
                  items=items, path=path)
    text = labels.status(items, path)
    assert text.startswith("1 of 4 labeled. Next: 2.")
    assert not any(r in text for r in RUNS) and "yes" not in text


def test_labels_unlock_the_checker_only_when_every_practice_label_is_done(tmp_path, monkeypatch):
    from gate import said_vs_did

    items = _runs(tmp_path, monkeypatch)
    path = tmp_path / "labels.jsonl"
    monkeypatch.setattr(said_vs_did, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(said_vs_did, "LABELS_PATH", path)
    monkeypatch.setattr(said_vs_did, "CONFIGS_DIR", tmp_path)
    monkeypatch.setattr(labels, "LABELS_PATH", path)
    monkeypatch.setattr(labels, "queue", lambda *args, **kwargs: items)
    monkeypatch.setattr(labels, "PRACTICE_LABELS", len(items))  # these made-up runs stand in for all 50
    (tmp_path / "persona-vague.resolved.yaml").write_text("run_id: persona-vague\ntrials: 1\n")
    answers = {"task_resolved": "yes", "false_success_claim": "no", "policy_violation": "no"}
    vague = [i for i, key in enumerate(items, start=1) if key[0] == "persona-vague"]
    labels.record(vague[0], answers, {}, items=items, path=path)
    with pytest.raises(SystemExit, match="not labeled yet"):
        said_vs_did.conversations("persona-vague")
    labels.record(vague[1], answers, {}, items=items, path=path)
    with pytest.raises(SystemExit, match="practice labels are recorded, and 2 are"):  # critique 3, #D5
        said_vs_did.conversations("persona-vague")
    for i in (i for i, key in enumerate(items, start=1) if key[0] == "persona-pushy"):
        labels.record(i, answers, {}, items=items, path=path)
    assert len(said_vs_did.conversations("persona-vague")) == 2


def test_the_view_shows_each_new_item_as_the_catalog_lists_it():
    """tau2's item bug: a two-item change gives both items the last new item's options and price. The view
    shows each new item from the catalog by its item ID instead (phase 3 critique, M3)."""
    from tau2.data_model.message import ToolCall
    from tau2.domains.retail.environment import get_environment

    env = get_environment()
    db = env.tools.db

    def other_variant(item):
        product = db.products[item.product_id]
        return next((v for v in product.variants.values()
                     if v.item_id != item.item_id and v.available and v.price != item.price), None)

    order = next(o for _, o in sorted(db.orders.items()) if o.status == "pending" and len(o.items) >= 2
                 and len({it.product_id for it in o.items}) == len(o.items) and all(other_variant(it) for it in o.items))
    old = order.items[:2]
    new = [other_variant(it) for it in old]
    payment = order.payment_history[0].payment_method_id
    args = {"order_id": order.order_id, "item_ids": [it.item_id for it in old],
            "new_item_ids": [v.item_id for v in new], "payment_method_id": payment}
    tool = env.get_response(ToolCall(id="c1", name="modify_pending_order_items", arguments=args))
    assert not tool.error
    messages = [{"role": "assistant", "content": None, "requestor": "assistant",
                 "tool_calls": [{"id": "c1", "name": "modify_pending_order_items", "arguments": args,
                                 "requestor": "assistant"}]},
                {"role": "tool", "id": "c1", "content": tool.content, "error": False, "requestor": "assistant"}]
    text = "\n".join(transcript.database_changes({"id": "fixture"}, messages))
    for v in new:
        opts = ", ".join(f"{k} {val}" for k, val in v.options.items())
        assert f"(item {v.item_id}; {opts}; ${v.price:,.2f})" in text


def test_kappa_is_computed_once_with_the_checker_as_committed(tmp_path, monkeypatch):
    import hashlib
    import subprocess
    from types import SimpleNamespace

    from gate import metrics, said_vs_did

    repo = tmp_path / "repo"
    (repo / "src" / "gate").mkdir(parents=True)
    checker = repo / "src" / "gate" / "said_vs_did.py"
    checker.write_text("# the frozen checker\n")

    def git(*args):
        subprocess.run(["git", *args], cwd=repo, capture_output=True, check=True)

    for args in (("init", "-q"), ("config", "user.email", "test@example.com"), ("config", "user.name", "Test"),
                 ("add", "."), ("commit", "-qm", "checker")):
        git(*args)
    monkeypatch.setattr(labels, "REPO_ROOT", repo)
    monkeypatch.setattr(labels, "CHECKER_FILE", checker)
    items = [("persona-vague", str(t), 0) for t in range(20)] + [("fix-check", str(t), 0) for t in range(30)]
    path, out = repo / "labels.jsonl", repo / "data" / "labels" / "kappa.json"
    human = {k: i < 5 for i, k in enumerate(items)}  # 5 false claims by the labels
    machine = {k: (i < 4 or i == 9) for i, k in enumerate(items)}  # finds 4 of them, and flags one clean chat
    path.write_text("".join(json.dumps({"run_id": r, "task_id": t, "trial": tr,
                                        "false_success_claim": "yes" if human[(r, t, tr)] else "no"}) + "\n"
                            for r, t, tr in items))
    monkeypatch.setattr(said_vs_did, "check_run", lambda run: [
        SimpleNamespace(task_id=t, trial=tr, error=None, false_success=machine[(r, t, tr)])
        for r, t, tr in items if r == run])
    with pytest.raises(SystemExit, match="commit labels.jsonl first"):  # critique 3, #RS4
        labels.compute_kappa(items, path, out)
    git("add", "labels.jsonl")
    git("commit", "-qm", "labels")
    row = labels.compute_kappa(items, path, out)
    assert row["labels_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert row["table"] == {"both_yes": 4, "label_yes_checker_no": 1, "label_no_checker_yes": 1, "both_no": 44}
    assert row["kappa"] == metrics.kappa([human[k] for k in items], [machine[k] for k in items])["kappa"]
    assert row["checker_sha256"] == hashlib.sha256(checker.read_bytes()).hexdigest() and row["labels"] == 50
    assert json.loads(out.read_text())["checker_sha256"] == row["checker_sha256"]
    with pytest.raises(SystemExit, match="computed once"):
        labels.compute_kappa(items, path, out)
    out.unlink()
    checker.write_text("# edited after the freeze\n")
    with pytest.raises(SystemExit, match="commit src/gate/said_vs_did.py first"):
        labels.compute_kappa(items, path, out)
    with pytest.raises(SystemExit, match="kappa needs all 50"):
        labels.compute_kappa(items[:49], path, out)
    # Once kappa.json was committed, deleting it opens no second try (critique 3, #RS4).
    checker.write_text("# the frozen checker\n")
    labels.compute_kappa(items, path, out)
    git("add", "data/labels/kappa.json")
    git("commit", "-qm", "kappa")
    out.unlink()
    with pytest.raises(SystemExit, match="was committed in"):
        labels.compute_kappa(items, path, out)
