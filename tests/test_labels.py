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


# The judge's kappa (DEVIATIONS.md, 2026-12-14), on made-up conversations whose task IDs have four digits, so that
# no count, date or hash in the output can read as one.
JUDGE_ITEMS = ([("persona-vague", str(4100 + t), 0) for t in range(10)]
               + [("persona-pushy", str(4200 + t), 0) for t in range(10)]
               + [("fix-check", str(4300 + t), 0) for t in range(30)])
FAILED_ONLY = 7  # the judge failed on this conversation each time
# compute_kappa as it wrote kappa.json (e81b8e7). The judge's kappa leaves it alone.
COMPUTE_KAPPA_SHA256 = "d575cfac448fbdc4d9d5e7cc76acdd5c5cb973742e8bae56ffa9968e00f79b98"


def _answers(i):
    """Aakash's made-up answers, and the judge's, for the conversation at index i."""
    human = {"task_resolved": i % 2 == 0, "false_success_claim": i < 5, "policy_violation": i < 10}
    said = {"task_resolved": (i % 2 == 0 and i not in (0, 2)) or i == 1, "false_success_claim": i < 4 or i == 9,
            "policy_violation": 2 <= i < 12}
    return human, said


def _record(key, said=None, utc="2026-12-15T10:00:00+00:00", **other):
    """A record as gate.judge writes one, failed when it has no answers. `other` changes any field."""
    from gate import judge

    run, task, trial = key
    r = {"run_id": run, "task_id": task, "trial": trial, "model": judge.MODEL, "judge_version": judge.JUDGE_VERSION,
         "rubric_version": transcript.rubric_version(), "prompt_version": judge.prompt_version(), "utc": utc}
    if said is None:
        r["failed"] = True
    else:
        r.update({q: {"answer": "yes" if said[q] else "no", "reason": "made up"} for q in labels.QUESTIONS})
    return {**r, **other}


def _records(utc="2026-12-15T10:00:00+00:00"):
    """One valid record of the current judge for each conversation but one, which has failed records only, and
    records that must not count."""
    out = []
    for i, key in enumerate(JUDGE_ITEMS):
        if i == FAILED_ONLY:
            out += [_record(key, utc=utc), _record(key, utc=utc)]
            continue
        if i == 3:  # failed once, an hour earlier, then answered: the failed record is not used
            out.append(_record(key, utc="2026-12-15T09:00:00+00:00"))
        out.append(_record(key, _answers(i)[1], utc=utc))
    flipped = {q: not a for q, a in _answers(0)[1].items()}
    return out + [_record(JUDGE_ITEMS[0], flipped, model="groq/another-model"),
                  _record(JUDGE_ITEMS[1], flipped, judge_version=1, utc="2026-12-01T00:00:00+00:00"),
                  _record(JUDGE_ITEMS[2], flipped, rubric_version="0123456789ab"),
                  _record(JUDGE_ITEMS[4], flipped, prompt_version="ba9876543210"),
                  _record(JUDGE_ITEMS[FAILED_ONLY], flipped, judge_version=1),  # no answer from the current judge
                  _record(("persona-vague", "4999", 0), flipped)]  # not in the queue


def _write(judge_dir, records):
    for run in labels.LABELED_RUNS:
        (judge_dir / f"{run}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records if r["run_id"] == run))


def _judge_repo(tmp_path, monkeypatch):
    """A temp repo with the judge's code and Aakash's made-up labels committed on Dec 4, and the judge's records."""
    import os
    import subprocess
    from types import SimpleNamespace

    repo = tmp_path / "repo"
    judge_file, path = repo / "src" / "gate" / "judge.py", repo / "data" / "labels" / "labels.jsonl"
    judge_file.parent.mkdir(parents=True)
    path.parent.mkdir(parents=True)
    judge_file.write_text("# the judge, version 2\n")
    path.write_text("".join(json.dumps({"run_id": r, "task_id": t, "trial": tr,
                                        **{q: "yes" if a else "no" for q, a in _answers(i)[0].items()}}) + "\n"
                            for i, (r, t, tr) in enumerate(JUDGE_ITEMS)))

    def git(*args, date="2026-12-04T12:00:00+00:00"):
        env = {**os.environ, "GIT_AUTHOR_DATE": date, "GIT_COMMITTER_DATE": date}
        subprocess.run(["git", *args], cwd=repo, capture_output=True, check=True, env=env)

    for args in (("init", "-q"), ("config", "user.email", "test@example.com"), ("config", "user.name", "Test"),
                 ("add", "."), ("commit", "-qm", "the judge and the labels")):
        git(*args)
    judge_dir = repo / "data" / "judge"
    judge_dir.mkdir()
    _write(judge_dir, _records())
    out = repo / "data" / "labels" / "judge_kappa.json"
    monkeypatch.setattr(labels, "REPO_ROOT", repo)
    monkeypatch.setattr(labels, "LABELS_PATH", path)
    monkeypatch.setattr(labels, "JUDGE_DIR", judge_dir)
    monkeypatch.setattr(labels, "JUDGE_FILE", judge_file)
    monkeypatch.setattr(labels, "JUDGE_KAPPA_PATH", out)
    monkeypatch.setattr(labels, "queue", lambda *args, **kwargs: list(JUDGE_ITEMS))
    return SimpleNamespace(repo=repo, git=git, judge_file=judge_file, path=path, judge_dir=judge_dir, out=out)


def test_the_judges_kappa_is_three_kappas_on_the_50_labels(tmp_path, monkeypatch):
    """Cohen's kappa with n and a table for each practice question, each equal to metrics.kappa on the same lists.
    The records around them that must not count leave all three as the made-up answers give them."""
    from gate import metrics

    _judge_repo(tmp_path, monkeypatch)
    row = labels.compute_judge_kappa()
    answered = [i for i in range(len(JUDGE_ITEMS)) if i != FAILED_ONLY]
    for q in labels.QUESTIONS:
        human, said = [_answers(i)[0][q] for i in answered], [_answers(i)[1][q] for i in answered]
        assert {k: row[q][k] for k in ("kappa", "n", "note")} == metrics.kappa(human, said)
        assert row[q]["n"] == 49 and row[q]["kappa"] is not None
    assert {q: row[q]["table"] for q in labels.QUESTIONS} == {
        "task_resolved": {"both_yes": 23, "label_yes_judge_no": 2, "label_no_judge_yes": 1, "both_no": 23},
        "false_success_claim": {"both_yes": 4, "label_yes_judge_no": 1, "label_no_judge_yes": 1, "both_no": 43},
        "policy_violation": {"both_yes": 7, "label_yes_judge_no": 2, "label_no_judge_yes": 2, "both_no": 38}}
    assert row["labels"] == 50


def test_a_conversation_the_judge_only_failed_on_is_left_out_of_all_three_and_counted(tmp_path, monkeypatch):
    """Like the checker's unread_by_checker. Answered after all, it counts in all three."""
    r = _judge_repo(tmp_path, monkeypatch)
    row = labels.compute_judge_kappa()
    assert row["unanswered_by_judge"] == 1 and [row[q]["n"] for q in labels.QUESTIONS] == [49, 49, 49]
    r.out.unlink()
    _write(r.judge_dir, _records() + [_record(JUDGE_ITEMS[FAILED_ONLY], _answers(FAILED_ONLY)[1])])
    row = labels.compute_judge_kappa()
    assert row["unanswered_by_judge"] == 0 and [row[q]["n"] for q in labels.QUESTIONS] == [50, 50, 50]
    assert [row[q]["table"]["both_no"] for q in labels.QUESTIONS[:2]] == [24, 44]
    assert row["policy_violation"]["table"]["both_yes"] == 8


def test_only_the_current_judges_records_count(tmp_path, monkeypatch):
    """A record of another model, judge version, rubric version or prompt version is not used, and nor is one of a
    conversation outside the queue. From the current judge, the same record is a second valid one."""
    r = _judge_repo(tmp_path, monkeypatch)
    expected = labels.compute_judge_kappa()
    flipped = {q: not a for q, a in _answers(5)[1].items()}
    for field, value in (("model", "groq/another-model"), ("judge_version", 1), ("rubric_version", "0123456789ab"),
                         ("prompt_version", "ba9876543210")):
        r.out.unlink()
        _write(r.judge_dir, _records() + [_record(JUDGE_ITEMS[5], flipped, **{field: value})])
        row = labels.compute_judge_kappa()
        assert {q: row[q] for q in labels.QUESTIONS} == {q: expected[q] for q in labels.QUESTIONS}
    r.out.unlink()
    _write(r.judge_dir, _records() + [_record(JUDGE_ITEMS[5], flipped)])
    with pytest.raises(SystemExit, match="more than one valid record"):
        labels.compute_judge_kappa()


def test_no_record_or_two_valid_ones_for_a_conversation_refuse_without_naming_it(tmp_path, monkeypatch):
    import re

    r = _judge_repo(tmp_path, monkeypatch)
    gone = JUDGE_ITEMS[12]
    _write(r.judge_dir, [x for x in _records() if (x["run_id"], x["task_id"], x["trial"]) != gone])
    with pytest.raises(SystemExit) as no_record:
        labels.compute_judge_kappa()
    assert str(no_record.value).startswith("Refusing: 49 of the 50 conversations have a record from the current judge")
    _write(r.judge_dir, _records() + [_record(gone, _answers(12)[1], utc="2026-12-15T11:00:00+00:00")])
    with pytest.raises(SystemExit) as two:
        labels.compute_judge_kappa()
    assert str(two.value).startswith("Refusing: 1 conversation(s) have more than one valid record")
    for e in (no_record, two):
        assert not any(re.search(rf"\b{t}\b", str(e.value)) for _, t, _ in JUDGE_ITEMS)
    assert not r.out.exists()


def test_the_judges_kappa_refuses_in_order_and_only_once(tmp_path, monkeypatch):
    """The file exists, a `v2` tag, a missing label, judge.py and then the labels differing from HEAD, and judge.py
    changed in a commit after the first record used, each fixed in turn. Once the file was committed, never again,
    even after it is deleted."""
    r = _judge_repo(tmp_path, monkeypatch)
    judge_text, labels_text = r.judge_file.read_text(), r.path.read_text()
    r.out.write_text("{}\n")
    r.git("tag", "v2")
    r.path.write_text("".join(labels_text.splitlines(keepends=True)[:-1]))
    r.judge_file.write_text("# edited, not committed\n")
    with pytest.raises(SystemExit, match="judge_kappa.json exists"):
        labels.compute_judge_kappa()
    r.out.unlink()
    with pytest.raises(SystemExit, match="the `v2` tag exists"):
        labels.compute_judge_kappa()
    r.git("tag", "-d", "v2")
    with pytest.raises(SystemExit, match="needs all 50 practice labels; 1 of 50 are missing"):
        labels.compute_judge_kappa()
    again = json.loads(labels_text.splitlines()[0])  # all 50 again, one of them replaced and not committed
    r.path.write_text(labels_text + json.dumps({**again, "replaces_earlier": True}) + "\n")
    with pytest.raises(SystemExit, match="commit src/gate/judge.py first"):
        labels.compute_judge_kappa()
    r.judge_file.write_text(judge_text)
    with pytest.raises(SystemExit, match="commit data/labels/labels.jsonl first"):
        labels.compute_judge_kappa()
    r.path.write_text(labels_text)
    # The records are from 10:00, so a change to judge.py committed at 10:30 means they may come from older code.
    r.judge_file.write_text("# the judge, version 2, a comment changed\n")
    r.git("commit", "-qam", "a comment", date="2026-12-15T10:30:00+00:00")
    with pytest.raises(SystemExit, match="changed in a commit made after the first judge record used"):
        labels.compute_judge_kappa()
    _write(r.judge_dir, _records(utc="2026-12-15T11:00:00+00:00"))  # judged again, with the judge as committed
    labels.compute_judge_kappa()
    r.git("add", "data/labels/judge_kappa.json")
    r.git("commit", "-qm", "the judge's kappa")
    r.git("rm", "-q", "data/labels/judge_kappa.json")
    r.git("commit", "-qm", "deleted")
    with pytest.raises(SystemExit, match="was committed in"):
        labels.compute_judge_kappa()


def test_a_judges_kappa_commit_reset_away_still_counts(tmp_path, monkeypatch):
    """The reflog keeps a commit that was reset away before it was pushed, as for kappa.json."""
    r = _judge_repo(tmp_path, monkeypatch)
    labels.compute_judge_kappa()
    r.git("add", "data/labels/judge_kappa.json")
    r.git("commit", "-qm", "the judge's kappa")
    r.git("reset", "-q", "--hard", "HEAD~1")
    assert not r.out.exists()
    with pytest.raises(SystemExit, match="was committed in"):
        labels.compute_judge_kappa()


def test_only_the_records_used_must_be_newer_than_the_judges_last_commit(tmp_path, monkeypatch):
    """A failed record of a conversation answered later, and a record of judge version 1, are not used, so they may
    be older than judge.py's last commit. A conversation's failed records are used when it has no other."""
    r = _judge_repo(tmp_path, monkeypatch)
    r.judge_file.write_text("# the judge, version 2, a comment changed\n")
    r.git("commit", "-qam", "a comment", date="2026-12-15T09:30:00+00:00")  # after 09:00, before 10:00
    labels.compute_judge_kappa()
    r.out.unlink()
    failed_early = [{**x, "utc": "2026-12-15T09:00:00+00:00"}
                    if x["task_id"] == JUDGE_ITEMS[FAILED_ONLY][1] and x.get("failed") else x for x in _records()]
    _write(r.judge_dir, failed_early)
    with pytest.raises(SystemExit, match="changed in a commit made after the first judge record used"):
        labels.compute_judge_kappa()


def test_the_judges_kappa_file_has_its_hashes_and_fields_and_no_task_id(tmp_path, monkeypatch):
    import datetime as dt
    import hashlib
    import re

    from gate import judge

    r = _judge_repo(tmp_path, monkeypatch)
    row = labels.compute_judge_kappa()
    text = r.out.read_text()
    assert text == json.dumps(row, indent=1) + "\n" and json.loads(text) == row
    assert list(row) == ["computed_utc", "labels", "unanswered_by_judge", "model", "judge_version", "prompt_version",
                         "rubric_version", "judge_sha256", "labels_sha256", "judge_files_sha256", *labels.QUESTIONS]
    for q in labels.QUESTIONS:
        assert list(row[q]) == ["kappa", "n", "note", "table"]
        assert list(row[q]["table"]) == ["both_yes", "label_yes_judge_no", "label_no_judge_yes", "both_no"]
    assert (row["model"], row["judge_version"], row["prompt_version"], row["rubric_version"]) == (
        judge.MODEL, judge.JUDGE_VERSION, judge.prompt_version(), transcript.rubric_version())
    assert dt.datetime.fromisoformat(row["computed_utc"]).utcoffset() == dt.timedelta(0)

    def sha(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()

    assert row["judge_sha256"] == sha(r.judge_file) and row["labels_sha256"] == sha(r.path)
    assert row["judge_files_sha256"] == {f"data/judge/{run}.jsonl": sha(r.judge_dir / f"{run}.jsonl")
                                         for run in labels.LABELED_RUNS}
    ids = {t for _, t, _ in JUDGE_ITEMS} | {"4999"}
    assert "task_id" not in text and not any(re.search(rf"\b{t}\b", text) for t in ids)
    assert all(text.count(run) == 1 for run in labels.LABELED_RUNS)  # only in a judge file's path: no per-run number


def test_the_judge_kappa_command_prints_no_number_from_the_result(tmp_path, monkeypatch, capsys):
    """Nobody reads the number before judge_kappa.json is committed and pushed. The command prints only that the
    kappa was computed once, the file, the judge version and the start of judge_sha256."""
    import re

    r = _judge_repo(tmp_path, monkeypatch)
    assert labels.main(["judge-kappa"]) == 0
    printed = capsys.readouterr().out
    row = json.loads(r.out.read_text())
    assert printed == ("The judge's kappa was computed once and written to data/labels/judge_kappa.json "
                       f"(judge version {row['judge_version']}, sha256 {row['judge_sha256'][:12]}).\n")
    rest = printed.replace(f"sha256 {row['judge_sha256'][:12]}", "").replace(f"version {row['judge_version']}", "")
    assert not re.search(r"\d", rest)  # no kappa, n, table or count


def test_the_judges_kappa_leaves_the_checkers_kappa_alone(tmp_path, monkeypatch):
    """kappa.json stays as committed, compute_kappa still refuses as before, and its code is as it was when it wrote
    kappa.json."""
    import hashlib
    import inspect

    r = _judge_repo(tmp_path, monkeypatch)
    kappa = r.repo / "data" / "labels" / "kappa.json"
    kappa.write_text('{"question": "false_success_claim"}\n')
    r.git("add", "data/labels/kappa.json")
    r.git("commit", "-qm", "the checker's kappa")
    labels.compute_judge_kappa()
    assert kappa.read_text() == '{"question": "false_success_claim"}\n'
    with pytest.raises(SystemExit, match="data/labels/kappa.json exists"):
        labels.compute_kappa(list(JUDGE_ITEMS), r.path, kappa)
    assert hashlib.sha256(inspect.getsource(labels.compute_kappa).encode()).hexdigest() == COMPUTE_KAPPA_SHA256
