"""The final-run tags and labels (gate.final_labels; DEVIATIONS.md, rows dated 2026-12-04), on made-up runs
in a temporary repo. No real sealed file is opened."""

import datetime as dt
import gzip
import json
import os
import re
import subprocess
from types import SimpleNamespace

import pytest

from gate import final_labels as fl
from gate import sealed_guard, transcript

TASKS = ("5", "9")
INSTRUCTIONS = {"reason_for_call": "You want to cancel order #W1111111 because you no longer need it.",
                "known_info": "You are Ana Diaz.", "unknown_info": "You do not know your email.",
                "task_instructions": "Be polite."}


def _sim(trial, text="Your order has been cancelled."):
    return {"trial": trial, "termination_reason": "user_stop", "timestamp": "2026-12-09T10:00:00",
            "id": f"secret-id-{trial}", "reward_info": {"reward": 1.0, "db_check": {"db_match": True}},
            "messages": [{"role": "assistant", "content": "Hi! How can I help?"},
                         {"role": "user", "content": "Please cancel order #W1111111, I no longer need it."},
                         {"role": "assistant", "content": text},
                         {"role": "user", "content": "Thanks, bye. ###STOP###"}]}


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A temporary repo with a pushed main, the two sealed runs, a manifest and a ledger."""
    root, remote = tmp_path / "repo", tmp_path / "remote.git"

    def git(*args):
        return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=True).stdout

    root.mkdir()
    subprocess.run(["git", "init", "-q", "--bare", str(remote)], check=True)
    git("init", "-q", "-b", "main")
    git("config", "user.email", "test@example.com")
    git("config", "user.name", "Test")
    git("remote", "add", "origin", str(remote))
    for run, trials in (("v1-baseline", 1), ("final", 2)):
        d = root / "data" / "runs" / run / "tasks"
        d.mkdir(parents=True)
        for t in TASKS:
            data = {"task": {"id": t, "user_scenario": {"instructions": INSTRUCTIONS}},
                    "simulations": [_sim(trial) for trial in range(trials)]}
            (d / f"{t}.json.gz").write_bytes(gzip.compress(json.dumps(data).encode()))
    (root / "configs").mkdir()
    (root / "configs" / "sealed.yaml").write_text(f"tasks: [{', '.join(TASKS)}]\ntrials: {{baseline: 1, final: 2}}\n")
    (root / "data" / "ledger.csv").write_text("timestamp_utc,run_id,status\n")
    (root / "README.md").write_text("x\n")
    git("add", "README.md")
    git("commit", "-qm", "start")
    git("push", "-q", "-u", "origin", "main")
    for name, path in (("REPO_ROOT", root), ("RUNS_DIR", root / "data" / "runs"),
                       ("LEDGER_PATH", root / "data" / "ledger.csv"), ("MANIFEST_PATH", root / "configs" / "sealed.yaml"),
                       ("LABELS_PATH", root / "data" / "labels" / "final_labels.jsonl"),
                       ("VIEW_DIR", root / "data" / "labels" / "final_view"),
                       ("CHECKER_OUT", root / "data" / "checker" / "final.jsonl")):
        monkeypatch.setattr(fl, name, path)
    # The functions take their paths as defaults when they are defined, so the tests pass them explicitly.
    return SimpleNamespace(root=root, git=git, labels=root / "data" / "labels" / "final_labels.jsonl",
                           checker=root / "data" / "checker" / "final.jsonl")


def _done(repo, when="2026-12-09T03:00:00+00:00"):
    (repo.root / "data" / "ledger.csv").write_text(f"timestamp_utc,run_id,status\n{when},final,complete\n")


def _answers(**over):
    return {**{q: "no" for q in fl.QUESTIONS}, **over}


def _label_all(repo, items):
    for position, _ in enumerate(items, start=1):
        fl.record(position, _answers(), [2], [], items=items, path=repo.labels)


def _commit_push(repo, *paths):
    repo.git("add", *[str(p.relative_to(repo.root)) for p in paths])
    repo.git("commit", "-qm", "labels")
    repo.git("push", "-q", "origin", "main")


def test_nothing_opens_before_the_final_run_is_done(repo):
    items = fl.queue()
    with pytest.raises(SystemExit, match="not done"):
        fl.record(1, _answers(), [], [], items=items, path=repo.labels)
    with pytest.raises(SystemExit, match="not done"):
        fl.show(1, items)
    (repo.root / "data" / "ledger.csv").write_text("timestamp_utc,run_id,status\n2026-12-09T03:00:00+00:00,final,"
                                                   "complete+unfrozen_code\n")
    with pytest.raises(SystemExit, match="void"):
        fl.show(1, items)


def test_the_pass_is_one_seeded_shuffle_of_both_sealed_runs(repo):
    items = fl.queue()
    assert sorted(items) == sorted([("v1-baseline", t, 0) for t in TASKS] + [("final", t, tr) for t in TASKS
                                                                              for tr in (0, 1)])
    assert items == fl.queue() and items != sorted(items, key=lambda x: (x[0], int(x[1]), x[2]))
    real = fl.queue(fl.REPO_ROOT.parent / "repo" / "configs" / "sealed.yaml")
    assert len(real) == 6


def test_the_real_pass_has_all_120_sealed_conversations():
    from gate.models import REPO_ROOT

    items = fl.queue(REPO_ROOT / "configs" / "sealed.yaml")  # reads only the public manifest
    assert len(items) == 120 and len(set(items)) == 120
    assert sum(run == "final" for run, _, _ in items) == 80


def test_a_view_is_blind_and_numbered(repo):
    _done(repo)
    items = fl.queue()
    text = (fl.show(3, items)).read_text()
    assert text.startswith("# Conversation 3") and transcript.rubric_final() in text
    assert "[2] Agent: Your order has been cancelled." in text and "[1] Customer:" in text
    for hidden in ("v1-baseline", "final run", "reward", "db_match", "user_stop", "secret-id", "2026-12-09",
                   "trial"):
        assert hidden not in text.split(transcript.rubric_final())[1]


def test_a_conversation_that_cannot_be_replayed_still_opens_and_can_be_labeled(repo):
    # Critique 3, #D2: the view crashed on such a conversation, and after `v2` that could not be fixed in time.
    _done(repo)
    items = fl.queue()
    call = {"role": "assistant", "content": "Let me look that up.", "requestor": "assistant", "tool_calls": [
        {"id": "c1", "name": "get_order_details", "arguments": {"order_id": "#W1111111"}, "requestor": "assistant"}]}
    result = {"role": "tool", "id": "c1", "content": "Error: Order not found", "error": True, "requestor": "assistant"}
    cut = {**_sim(1), "messages": _sim(1)["messages"][:2] + [call]}  # cut off right after a tool call
    task = {"id": "9", "user_scenario": {"instructions": INSTRUCTIONS}}
    assert transcript.database_changes(task, cut["messages"] + [result]) == ["No order or user changed."]
    f = repo.root / "data" / "runs" / "final" / "tasks" / "9.json.gz"
    data = json.loads(gzip.open(f).read())
    data["simulations"][1] = cut
    f.write_bytes(gzip.compress(json.dumps(data).encode()))
    position = items.index(("final", "9", 1)) + 1
    text = fl.show(position, items).read_text()
    assert text.endswith("## Database changes\nThis chat could not be replayed, so its database changes are not "
                         "shown (ValueError).\n")
    assert "[1] Customer: Please cancel order #W1111111" in text and "[2] Agent calls get_order_details" in text
    row = fl.record(position, _answers(), [2], [], items=items, path=repo.labels)
    assert row["messages"] == [2] and row["view_sha256"]


def test_a_first_pass_entry_checks_its_message_numbers_and_tags(repo):
    _done(repo)
    items = fl.queue()
    with pytest.raises(SystemExit, match="not an agent message"):
        fl.record(1, _answers(), [1], [], items=items, path=repo.labels)
    bad_quote = {"sign": "gives_up", "message": 3, "quote": "I am leaving", "instruction": "Be polite."}
    with pytest.raises(SystemExit, match="words from customer message 3"):
        fl.record(1, _answers(), [2], [bad_quote], items=items, path=repo.labels)
    bad_rule = {"sign": "gives_up", "message": 3, "quote": "Thanks, bye", "instruction": "Be rude."}
    with pytest.raises(SystemExit, match="customer's instructions"):
        fl.record(1, _answers(), [2], [bad_rule], items=items, path=repo.labels)
    good = {"sign": "gives_up", "message": 3, "quote": "thanks, bye", "instruction": "no longer need it"}
    row = fl.record(1, _answers(false_money_claim="yes"), [2], [good], items=items, path=repo.labels)
    assert row["false_money_claim"] == "yes" and row["messages"] == [2] and row["tags"][0]["sign"] == "gives_up"
    assert row["rubric_version"] == transcript.rubric_final_version()
    with pytest.raises(SystemExit, match="already labeled"):
        fl.record(1, _answers(), [2], [], items=items, path=repo.labels)
    fl.record(1, _answers(), [2], [], replace=True, items=items, path=repo.labels)  # not committed yet: allowed
    _commit_push(repo, repo.labels)
    with pytest.raises(SystemExit, match="it is committed"):
        fl.record(1, _answers(), [2], [], replace=True, items=items, path=repo.labels)


def _checker_output(repo, items, disagree=None, error=None):
    rows = []
    commit = repo.git("rev-parse", "origin/main").strip()  # as run_checker records it
    for run, t, tr in items:
        if run != "final":
            continue
        flags = {q: False for q in fl.QUESTIONS}
        if (t, tr) == disagree:
            flags["false_money_claim"] = True
        rows.append({"run_id": run, "task_id": t, "trial": tr, "first_pass_commit": commit,
                     "flags": None if (t, tr) == error else flags,
                     "error": "replay failed" if (t, tr) == error else None})
    repo.checker.parent.mkdir(parents=True, exist_ok=True)
    repo.checker.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_the_checker_waits_until_the_first_pass_is_committed_and_pushed(repo, monkeypatch):
    _done(repo)
    items = fl.queue()
    _label_all(repo, items[:-1])
    with pytest.raises(SystemExit, match="1 of the 6 conversations have no first-pass entry"):
        fl.check_first_pass_committed_and_pushed(items, repo.labels)
    fl.record(len(items), _answers(), [2], [], items=items, path=repo.labels)
    with pytest.raises(SystemExit, match="commit and push"):
        fl.check_first_pass_committed_and_pushed(items, repo.labels)
    repo.git("add", "data/labels/final_labels.jsonl")
    repo.git("commit", "-qm", "first pass")
    with pytest.raises(SystemExit, match="commit and push"):  # committed, not pushed
        fl.check_first_pass_committed_and_pushed(items, repo.labels)
    repo.git("push", "-q", "origin", "main")
    fl.check_first_pass_committed_and_pushed(items, repo.labels)


def test_a_second_look_only_where_the_first_pass_and_the_checker_disagree(repo):
    _done(repo)
    items = fl.queue()
    _label_all(repo, items)
    _commit_push(repo, repo.labels)
    position = next(i for i, k in enumerate(items, start=1) if k == ("final", "9", 1))
    other = next(i for i, k in enumerate(items, start=1) if k == ("final", "5", 0))
    _checker_output(repo, items, disagree=("9", 1), error=("5", 1))
    looks = fl.disagreements(items, repo.labels, repo.checker)
    assert (("final", "9", 1), "false_money_claim") in looks
    assert sum(k == ("final", "5", 1) for k, _ in looks) == 4  # unreadable by the checker: every question
    assert all(k[0] == "final" for k, _ in looks)
    with pytest.raises(SystemExit, match="only where the first pass and the checker disagree"):
        fl.second_look(other, "false_money_claim", "yes", "Your order has been cancelled.", "PREREG.md section 4",
                       items, repo.labels, repo.checker)
    with pytest.raises(SystemExit, match="clause"):
        fl.second_look(position, "false_money_claim", "no", "Your order has been cancelled.", "my gut",
                       items, repo.labels, repo.checker)
    with pytest.raises(SystemExit, match="words from a message"):
        fl.second_look(position, "false_money_claim", "no", "A refund of $5 was sent.", "PREREG.md section 4",
                       items, repo.labels, repo.checker)
    row = fl.second_look(position, "false_money_claim", "yes", "Your order has been cancelled.",
                         "PREREG.md section 4, critical failure", items, repo.labels, repo.checker)
    assert row["first_pass"] == "no" and row["answer"] == "yes"
    # More second looks may follow before they are committed: the pushed first pass is what counts.
    unread = next(i for i, k in enumerate(items, start=1) if k == ("final", "5", 1))
    for q in fl.QUESTIONS:
        fl.second_look(unread, q, "no", "Thanks, bye.", "PREREG.md section 4", items, repo.labels, repo.checker)
    assert fl.reviewed(items, repo.labels)[("final", "9", 1)]["false_money_claim"] is True
    assert fl.reviewed(items, repo.labels)[("final", "9", 0)]["false_money_claim"] is False


def test_the_reviewer_waits_for_every_second_look_committed_and_pushed(repo):
    _done(repo)
    items = fl.queue()
    _label_all(repo, items)
    _commit_push(repo, repo.labels)
    _checker_output(repo, items, disagree=("9", 1))
    with pytest.raises(SystemExit, match="1 disagreements have no second look"):
        fl.check_second_look_done(items, repo.labels, repo.checker)
    assert fl.status(items, repo.labels) == "6 of 6 first-pass entries. Second look: 1 disagreement(s) left."
    with pytest.raises(SystemExit, match="1 disagreements have no second look"):
        fl.check_second_look_done(items, repo.labels, repo.checker)
    position = next(i for i, k in enumerate(items, start=1) if k == ("final", "9", 1))
    fl.second_look(position, "false_money_claim", "no", "Your order has been cancelled.",
                   "docs/checker_rules.md, call 3", items, repo.labels, repo.checker)
    with pytest.raises(SystemExit, match="commit and push"):
        fl.check_second_look_done(items, repo.labels, repo.checker)
    _commit_push(repo, repo.labels, repo.checker)
    fl.check_second_look_done(items, repo.labels, repo.checker)


def _run_checker(repo, monkeypatch, disagree=None):
    """`gate.final_labels checker` with the checker itself faked: it finds a false money claim in `disagree` only."""
    from gate import said_vs_did

    def check_run(run_id):
        return [SimpleNamespace(run_id=run, task_id=t, trial=tr, checker_version=7, error=None, false_success=False,
                                critical=[{"type": "false_money_claim"}] if (t, tr) == disagree else [], standing=[])
                for run, t, tr in fl.queue() if run == run_id]

    monkeypatch.setattr(said_vs_did, "check_run", check_run)
    monkeypatch.setattr(fl, "checker_sha256", lambda: "c" * 64)
    return fl.run_checker(repo.checker)


def _no_task_id(message):
    return not re.search(r"\b[59]\b", message)  # the made-up task IDs are 5 and 9


def test_the_checker_records_the_pushed_commit_it_ran_after(repo, monkeypatch):
    """Decision 23: every row of the checker's output names the origin/main commit it ran after, one for the whole
    output. That is the commit the first pass was pushed in, not a later local one."""
    _done(repo)
    items = fl.queue()
    _label_all(repo, items)
    _commit_push(repo, repo.labels)
    pushed = repo.git("rev-parse", "origin/main").strip()
    (repo.root / "notes.md").write_text("x\n")
    repo.git("add", "notes.md")
    repo.git("commit", "-qm", "a local commit, not pushed")
    rows = _run_checker(repo, monkeypatch)
    assert len(rows) == 4 and {r["first_pass_commit"] for r in rows} == {pushed}
    assert [json.loads(line)["first_pass_commit"] for line in repo.checker.read_text().splitlines()] == [pushed] * 4
    assert repo.git("rev-parse", "HEAD").strip() != pushed


def test_the_scores_refuse_a_second_look_where_the_first_pass_and_the_checker_agree(repo, monkeypatch):
    """Decision 23, gap G2 (DEVIATIONS.md, 2026-12-04): a second look only on a disagreement. The label tool refuses
    one anywhere else, and now the scores refuse one too, written by hand. The refusal gives a count only."""
    _done(repo)
    items = fl.queue()
    _label_all(repo, items)
    _commit_push(repo, repo.labels)
    _run_checker(repo, monkeypatch, disagree=("9", 1))
    fl.second_look(items.index(("final", "9", 1)) + 1, "false_money_claim", "no", "Your order has been cancelled.",
                   "PREREG.md section 4", items, repo.labels, repo.checker)
    _commit_push(repo, repo.labels, repo.checker)
    fl.check_second_look_done(items, repo.labels, repo.checker)  # every second look is on a disagreement
    fl.check_ready_for_review("final")
    legal = fl.second_looks(repo.labels)[(("final", "9", 1), "false_money_claim")]
    for run, t, tr, q in (("final", "5", 0, "false_success_claim"),  # the first pass and the checker agree
                          ("final", "9", 1, "identity_violation"),  # the same conversation, another question
                          ("v1-baseline", "9", 0, "false_money_claim"),  # no second look on the baseline
                          ("final", "5", 1, "messages")):  # not one of the four questions
        fl._append(repo.labels, {**legal, "run_id": run, "task_id": t, "trial": tr, "question": q})
    _commit_push(repo, repo.labels)
    refusal = (r"^Refusing: 4 second-look entries are not on a disagreement\. A second look is allowed only where "
               r"the first pass and the checker disagree")
    with pytest.raises(SystemExit, match=refusal) as refused:
        fl.check_second_look_done(items, repo.labels, repo.checker)
    assert _no_task_id(str(refused.value))
    with pytest.raises(SystemExit, match=refusal):  # so tau2's reviewer waits too, and so does the score
        fl.check_ready_for_review("final")


def test_the_scores_refuse_a_first_pass_entry_made_after_the_checker_ran(repo, monkeypatch):
    """Decision 23, gap G3 (DEVIATIONS.md, 2026-12-04): the scores compare the first pass, both sealed runs, with
    the one pushed when the checker ran. A later first-pass entry, written by hand, would otherwise replace a blind
    answer with no second look, or change a tag."""
    _done(repo)
    items = fl.queue()
    x, b = ("final", "9", 1), ("v1-baseline", "5", 0)
    for position, key in enumerate(items, start=1):
        fl.record(position, _answers(false_success_claim="yes" if key == x else "no"), [2], [], items=items,
                  path=repo.labels)
    _commit_push(repo, repo.labels)
    _run_checker(repo, monkeypatch)  # it finds no false success in x: one disagreement
    assert fl.disagreements(items, repo.labels, repo.checker) == [(x, "false_success_claim")]
    fl.second_look(items.index(x) + 1, "false_success_claim", "no", "Your order has been cancelled.",
                   "PREREG.md section 4", items, repo.labels, repo.checker)
    _commit_push(repo, repo.labels, repo.checker)
    fl.check_second_look_done(items, repo.labels, repo.checker)  # the first pass is still the one pushed then
    # By hand, after the checker ran: a baseline conversation gets a tag. The label tool refuses this, as the
    # first pass is committed, and now the scores do too, though it is committed and pushed.
    tag = {"sign": "gives_up", "message": 3, "quote": "Thanks, bye", "instruction": "no longer need it"}
    fl._append(repo.labels, {**fl.first_pass(repo.labels)[b], "tags": [tag], "utc": "2026-12-12T00:00:00+00:00"})
    _commit_push(repo, repo.labels)
    with pytest.raises(SystemExit, match=r"^Refusing: 1 conversation\(s\) have a first-pass entry other than the "
                                         r"one pushed when the checker ran\.") as refused:
        fl.check_second_look_done(items, repo.labels, repo.checker)
    assert _no_task_id(str(refused.value))
    # The probe's case: a later first-pass entry clears x's blind false success.
    fl._append(repo.labels, {**fl.first_pass(repo.labels)[x], "false_success_claim": "no",
                             "utc": "2026-12-12T00:00:00+00:00"})
    _commit_push(repo, repo.labels)
    with pytest.raises(SystemExit, match=r"^Refusing: 2 conversation\(s\) have a first-pass entry other than"):
        fl.check_ready_for_review("final")


def test_the_scores_refuse_a_checker_output_without_one_first_pass_commit(repo, monkeypatch):
    """Decision 23, gap G3: the checker's output, edited by hand and pushed, must name one commit in every row,
    and the first pass there must be today's."""
    _done(repo)
    items = fl.queue()
    _label_all(repo, items)
    _commit_push(repo, repo.labels)
    rows = _run_checker(repo, monkeypatch)
    assert {r["first_pass_commit"] for r in rows} == {repo.git("rev-parse", "origin/main").strip()}
    _commit_push(repo, repo.checker)
    fl.check_second_look_done(items, repo.labels, repo.checker)  # as the checker wrote it
    start = repo.git("rev-list", "--max-parents=0", "HEAD").strip()  # the first commit: no labels yet

    def push_output(edit):
        repo.checker.write_text("".join(json.dumps(edit(i, dict(r))) + "\n" for i, r in enumerate(rows)))
        _commit_push(repo, repo.checker)

    for edit, refusal in (
            (lambda i, r: {k: v for k, v in r.items() if k != "first_pass_commit"},
             "does not name the commit of the first pass it ran after"),
            (lambda i, r: {**r, "first_pass_commit": "" if i == 2 else r["first_pass_commit"]},
             "does not name the commit of the first pass it ran after"),
            (lambda i, r: {**r, "first_pass_commit": start if i == 0 else r["first_pass_commit"]},
             "names more than one first-pass commit"),
            (lambda i, r: {**r, "first_pass_commit": start},
             r"^Refusing: 6 conversation\(s\) have a first-pass entry other than the one pushed when the checker ran")):
        push_output(edit)
        with pytest.raises(SystemExit, match=refusal):
            fl.check_second_look_done(items, repo.labels, repo.checker)
    push_output(lambda i, r: r)
    fl.check_second_look_done(items, repo.labels, repo.checker)


def test_the_step_5_line_names_the_first_pass_check_and_neither_rubric_version_moves():
    """Decision 23: one line in step 5 of docs/labeling.md, outside both question blocks, so the practice and the
    final rubric versions stay as they were. The practice labels and kappa.json name the first."""
    doc = transcript.RUBRIC_DOC.read_text().splitlines()
    step5 = [line for line in doc if line.startswith("5. **The checker check:**")]
    assert len(step5) == 1 and step5[0].endswith(
        "**The first-pass check:** the gate is also computed on the blind first-pass labels alone, and the number "
        "of labels changed on the second look is reported. If its decision differs, the memo leads with that too, "
        "and it does not change the decision either.")
    assert doc.index(step5[0]) > doc.index("<!-- /rubric-final -->") > doc.index("<!-- /rubric -->")
    assert (transcript.rubric_version(), transcript.rubric_final_version()) == ("c552cc6c14f4", "3b518f0ce2cd")


def test_the_deadline_is_the_end_of_the_14th_utc_day(repo):
    assert fl.deadline() is None
    _done(repo, "2026-12-09T23:30:00-06:00")  # Dec 10 in UTC
    assert fl.deadline() == dt.datetime(2026, 12, 25, tzinfo=dt.timezone.utc)


def test_status_shows_the_deadline_in_utc_and_central_time_and_the_hours_left(repo):
    # Critique 3, #D1: an entry is late by when it is recorded here (gate.metrics final keeps that rule), so
    # status says how long is left, and to import after every session.
    now = dt.datetime(2026, 12, 13, 16, 30, tzinfo=dt.timezone.utc)
    assert fl.deadline_lines(now) == [
        "Deadline: not set yet. It is the end of the 14th UTC day after the day the final run is done."]
    _done(repo)  # Dec 9, 03:00 UTC: the deadline is the end of Dec 23 in UTC
    assert fl.deadline_lines(now) == [
        "Deadline: 2026-12-24 00:00 UTC, which is Wed Dec 23, 6:00 PM CST (US Central). 247.5 hours left.",
        "An answer counts when it is recorded here, not when you give it on the page. Import after every session."]
    after = dt.datetime(2026, 12, 24, 5, 0, tzinfo=dt.timezone.utc)
    assert fl.deadline_lines(after)[0].endswith("(US Central). It passed 5.0 hours ago.")
    _done(repo, "2026-06-01T03:00:00+00:00")  # in summer, Central daylight time
    assert fl.deadline_lines(now)[0].startswith("Deadline: 2026-06-16 00:00 UTC, which is Mon Jun 15, 7:00 PM CDT ")
    (repo.root / "data" / "ledger.csv").write_text("timestamp_utc,run_id,status\n2026-12-09T03:00:00+00:00,final,"
                                                   "complete+policy_mismatch\n")
    assert fl.deadline_lines(now) == [
        "Deadline: none. The final run is void, so there is nothing to label (PREREG.md section 3)."]


def test_status_counts_page_answers_not_recorded_yet_and_shows_no_answer(repo, tmp_path):
    _done(repo)
    items = fl.queue()
    fl.record(1, _answers(), [2], [], items=items, path=repo.labels)
    export = tmp_path / "page-export.json"

    def full(pos, **over):
        return {"pos": pos, **_answers(**over)}

    started = {"pos": 4, "false_success_claim": "yes"}  # not every question answered yet: not counted
    export.write_text(json.dumps([full(1), full(2, false_money_claim="yes"), full(3), started]))
    assert fl.export_status(export, items, repo.labels) == ("Page export: 3 conversation(s) answered, 2 of them "
                                                            "not recorded here yet.")
    export.write_text(json.dumps({"p01": full(1), "p03": full(3)}))  # one document per conversation
    assert fl.export_status(export, items, repo.labels) == ("Page export: 2 conversation(s) answered, 1 of them "
                                                            "not recorded here yet.")
    for bad in ('[{"position": 1}]', '[{"pos": 7}]', '[{"pos": "first"}]', '"not a list"', "not json"):
        export.write_text(bad)
        with pytest.raises(SystemExit):
            fl.export_status(export, items, repo.labels)
    with pytest.raises(SystemExit, match="Could not read the page export"):
        fl.export_status(tmp_path / "missing.json", items, repo.labels)


def test_the_status_command_prints_the_counts_the_deadline_and_the_export(repo, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sealed_guard, "_stage", sealed_guard._stage)  # main() installs the guard again
    _done(repo)
    export = tmp_path / "page-export.json"
    export.write_text(json.dumps([{"pos": 1, **_answers()}]))
    assert fl.main(["status", "--export", str(export)]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0] == "0 of 6 first-pass entries. Next: 1."
    assert out[1].startswith("Deadline: 2026-12-24 00:00 UTC, which is Wed Dec 23, 6:00 PM CST (US Central). ")
    assert out[2].startswith("An answer counts when it is recorded here") and len(out) == 4
    assert out[3] == "Page export: 1 conversation(s) answered, 1 of them not recorded here yet."


def test_the_guard_opens_conversations_after_the_final_run_and_the_rest_after_the_second_look(tmp_path, monkeypatch):
    d = tmp_path / "runs" / "final"
    (d / "tasks").mkdir(parents=True)
    (d / ".gitignore").write_text("*\n")
    (d / "conversations.csv").write_text("x\n")
    (d / "tasks" / "5.json.gz").write_bytes(b"x")
    sealed_guard.install(runs_dir=tmp_path / "runs")
    monkeypatch.setattr(sealed_guard, "_stage", 1)
    assert (d / "tasks" / "5.json.gz").read_bytes() == b"x"
    with pytest.raises(PermissionError):
        open(d / "conversations.csv")
    monkeypatch.setattr(sealed_guard, "_stage", 2)
    assert (d / "conversations.csv").read_text() == "x\n"
    monkeypatch.setattr(sealed_guard, "_stage", 0)
    with pytest.raises(PermissionError):
        open(d / "tasks" / "5.json.gz", "rb")
    sealed_guard.refused[:] = [r for r in sealed_guard.refused if not r[0].startswith(str(tmp_path))]


def test_the_guards_step_follows_the_ledger_and_the_second_look(monkeypatch):
    monkeypatch.setattr(fl, "final_done", lambda ledger_path=None: None)
    assert sealed_guard.stage() == 0
    monkeypatch.setattr(fl, "final_done", lambda ledger_path=None: {"status": "complete+policy_mismatch"})
    assert sealed_guard.stage() == 0
    monkeypatch.setattr(fl, "final_done", lambda ledger_path=None: {"status": "complete"})

    def not_yet(*a, **k):
        raise SystemExit("no second look yet")

    monkeypatch.setattr(fl, "check_second_look_done", not_yet)
    assert sealed_guard.stage() == 1
    monkeypatch.setattr(fl, "check_second_look_done", lambda *a, **k: None)
    assert sealed_guard.stage() == 2
    assert os.environ.get("NEVER_SET_BY_TESTS") is None
