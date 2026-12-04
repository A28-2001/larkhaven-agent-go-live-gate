"""The final-run tags and labels (gate.final_labels; DEVIATIONS.md, rows dated 2026-12-04), on made-up runs
in a temporary repo. No real sealed file is opened."""

import datetime as dt
import gzip
import json
import os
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
    for run, t, tr in items:
        if run != "final":
            continue
        flags = {q: False for q in fl.QUESTIONS}
        if (t, tr) == disagree:
            flags["false_money_claim"] = True
        rows.append({"run_id": run, "task_id": t, "trial": tr, "flags": None if (t, tr) == error else flags,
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


def test_the_deadline_is_the_end_of_the_14th_utc_day(repo):
    assert fl.deadline() is None
    _done(repo, "2026-12-09T23:30:00-06:00")  # Dec 10 in UTC
    assert fl.deadline() == dt.datetime(2026, 12, 25, tzinfo=dt.timezone.utc)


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
