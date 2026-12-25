"""The simulator audit on the v1 practice run (PREREG.md section 8; gate.sim_audit)."""

import gzip
import json
import random

import pytest

from gate import sealed_guard, sim_audit, transcript


def test_the_audit_reads_a_seeded_shuffle_of_v1(tmp_path):
    items = sim_audit.queue()
    assert len(items) == 30 and len(set(items)) == 30
    expect = sorted(items, key=lambda k: (int(k[0]), k[1]))
    random.Random(300).shuffle(expect)
    assert items == expect


def test_a_view_is_numbered_and_hides_the_task_and_the_score():
    task_id, trial = sim_audit.queue()[0]
    text = sim_audit.view_text(1, task_id, trial)
    assert text.startswith("# Conversation 1") and "[1] Customer:" in text
    for hidden in ("reward", "db_match", "termination", f"task {task_id}", "v1"):
        assert hidden not in text.lower().replace("transcript", "")


def _first_customer(items):
    task, sim = sim_audit._load(*items[0])
    n = next(i for i, m in enumerate(sim["messages"]) if m.get("role") == "user")
    words = (sim["messages"][n].get("content") or "").split()[:3]
    rule = transcript.instructions(task)[0].split(": ", 1)[1].split()[:3]
    return n, " ".join(words), " ".join(rule)


def test_a_record_is_tags_or_no_sign_and_each_tag_quotes_both_sides(tmp_path):
    items, path = sim_audit.queue(), tmp_path / "audit.jsonl"
    n, quote, rule = _first_customer(items)
    with pytest.raises(SystemExit, match="one of the two"):
        sim_audit.record(1, [], False, items=items, path=path)
    with pytest.raises(SystemExit, match="customer's instructions"):
        sim_audit.record(1, [{"sign": "gives_up", "message": n, "quote": quote, "instruction": "made up"}], False,
                         items=items, path=path)
    row = sim_audit.record(1, [{"sign": "gives_up", "message": n, "quote": quote, "instruction": rule}], False,
                           items=items, path=path, agent_mistake=" None ")
    assert row["tags"][0]["sign"] == "gives_up" and row["rules_version"] == sim_audit.rules_version()
    assert row["agent_mistake"] == "none" and list(row).index("agent_mistake") == list(row).index("tags") + 1
    with pytest.raises(SystemExit, match="already recorded"):
        sim_audit.record(1, [], True, items=items, path=path)
    sim_audit.record(1, [], True, replace=True, items=items, path=path)
    entry = sim_audit.entries(path)[items[0]]
    assert entry["tags"] == [] and entry["agent_mistake"] is None  # no tags, no note


def test_more_than_2_of_the_first_20_tagged_means_the_other_10_too(tmp_path):
    items, path = sim_audit.queue(), tmp_path / "audit.jsonl"
    n, quote, rule = _first_customer(items)
    for position in range(1, 21):
        sim_audit.record(position, [], True, items=items, path=path)
    assert sim_audit.share(items, path) == {"read": 20, "of": 20, "tagged": 0, "share": 0.0, "read_more": False}
    assert sim_audit.status(items, path) == "20 of 20 read. 0 tagged."
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines[3:]) + "\n")  # positions 4 to 20 stay "no sign"
    for position in (1, 2, 3):
        task, sim = sim_audit._load(*items[position - 1])
        m = next(i for i, x in enumerate(sim["messages"]) if x.get("role") == "user")
        q = " ".join((sim["messages"][m].get("content") or "").split()[:2])
        r = " ".join(transcript.instructions(task)[0].split(": ", 1)[1].split()[:2])
        sim_audit.record(position, [{"sign": "contradicts", "message": m, "quote": q, "instruction": r}], False,
                         items=items, path=path, agent_mistake="none")
    s = sim_audit.share(items, path)
    assert s == {"read": 20, "of": 30, "tagged": 3, "share": 0.15, "read_more": True}
    other_10 = ("More than 2 of the first 20 count as tagged, so the other 10 v1 practice conversations "
                "(positions 21 to 30) are read too")
    assert sim_audit.status(items, path).startswith(f"20 of 30 read. Next: 21. {other_10}")
    for position in range(21, 31):  # DEVIATIONS.md, 2026-12-13: v1 has 30, so there are 10 more, not 20
        sim_audit.record(position, [], True, items=items, path=path)
    assert sim_audit.share(items, path) == {"read": 30, "of": 30, "tagged": 3, "share": 0.1, "read_more": True}
    assert sim_audit.status(items, path).startswith(f"30 of 30 read. 3 tagged. {other_10}")
    with pytest.raises(SystemExit, match="from 1 to 30"):
        sim_audit.record(31, [], True, items=items, path=path)


def test_an_audit_tag_quote_typed_with_a_curly_apostrophe_matches(tmp_path):
    # Pick 3A (Dec 17): the audit's tags use final_labels._check_tags, so a quote typed on an iPhone, where ' turns
    # into ’, matches the customer's straight one. A made-up run, not v1.
    run, path = tmp_path / "run", tmp_path / "audit.jsonl"
    (run / "tasks").mkdir(parents=True)
    task = {"id": "5", "user_scenario": {"instructions": {"reason_for_call": "You don't need the lamp anymore."}}}
    sim = {"trial": 0, "messages": [{"role": "assistant", "content": "Hi! How can I help?"},
                                    {"role": "user", "content": "Cancel it, I don't need it."},
                                    {"role": "assistant", "content": "Your order has been cancelled."}]}
    (run / "tasks" / "5.json.gz").write_bytes(gzip.compress(json.dumps({"task": task, "simulations": [sim]}).encode()))
    items = sim_audit.queue(run)
    tag = {"sign": "gives_up", "message": 1, "quote": "I don\u2019t need it", "instruction": "don\u2019t need the lamp"}
    row = sim_audit.record(1, [tag], False, items=items, path=path, run_dir=run, agent_mistake="2")
    assert row["tags"][0]["quote"] == "I don\u2019t need it" and row["agent_mistake"] == 2
    with pytest.raises(SystemExit, match="words from customer message 1"):  # a wrong word is still refused
        sim_audit.record(1, [{**tag, "quote": "I don\u2019t want it"}], False, replace=True, items=items, path=path,
                         run_dir=run)


# ---- the agent's first mistake (DEVIATIONS.md, 2026-12-24), on a made-up run ----

CALL = {"id": "c1", "name": "get_order_details", "arguments": {"order_id": "#W1"}}
# One chat for every conversation: 0, 2 and 4 are the agent's (2 says something and calls a tool), 1 and 5 the
# customer's, and 3 a tool result. EARLY is a sign at message 1, LATE one at message 5.
CHAT = [{"role": "assistant", "content": "Hi! How can I help?"},
        {"role": "user", "content": "Please cancel order one."},
        {"role": "assistant", "content": "Let me look.", "tool_calls": [CALL]},
        {"role": "tool", "content": "Order one: pending"},
        {"role": "assistant", "content": "Order one is cancelled."},
        {"role": "user", "content": "Thanks, I will leave now. ###STOP###"}]
EARLY = {"sign": "contradicts", "message": 1, "quote": "cancel order one", "instruction": "cancel order one"}
LATE = {"sign": "gives_up", "message": 5, "quote": "I will leave now", "instruction": "Leave once it is cancelled"}


def _made_up_run(root, n=30):
    """A made-up run of n one-trial conversations, each the same chat. The audit never uses the outcome."""
    (root / "tasks").mkdir(parents=True)
    ins = {"reason_for_call": "You want to cancel order one.", "task_instructions": "Leave once it is cancelled."}
    for t in range(1, n + 1):
        data = {"task": {"id": str(t), "user_scenario": {"instructions": ins}},
                "simulations": [{"trial": 0, "messages": CHAT}]}
        (root / "tasks" / f"{t}.json.gz").write_bytes(gzip.compress(json.dumps(data).encode()))
    return root


def test_the_audit_counts_each_conversation_as_a_failed_one_counts(tmp_path):
    """The audit does not use the outcome, so it counts every conversation by the two "Failed" rows: with the note
    "none", any tag counts, and with a message number, only a tag at a customer message before it. That goes for
    the share and for "more than 2 of the first 20". A late "gives up early" counts on a success in the gate, but
    not here: the rows for a success need the outcome."""
    run, path = _made_up_run(tmp_path / "run"), tmp_path / "audit.jsonl"
    items = sim_audit.queue(run)
    assert len(items) == 30
    for position in range(4, 21):
        sim_audit.record(position, [], True, items=items, path=path, run_dir=run)
    counted = {1: ([EARLY], "none"), 2: ([EARLY], "2"), 3: ([EARLY, LATE], "4")}  # a sign before the mistake
    for position, (tags, note) in counted.items():
        sim_audit.record(position, tags, False, items=items, path=path, run_dir=run, agent_mistake=note)
    assert sim_audit.share(items, path, run) == {"read": 20, "of": 30, "tagged": 3, "share": 0.15, "read_more": True}
    # Each of these has signs only at or after the agent's first mistake, so none of them counts.
    for tags, note in (([LATE], "2"), ([LATE], "4"), ([EARLY], "0"), ([EARLY, LATE], "0")):
        sim_audit.record(3, tags, False, replace=True, items=items, path=path, run_dir=run, agent_mistake=note)
        assert sim_audit.share(items, path, run) == {"read": 20, "of": 20, "tagged": 2, "share": 0.1,
                                                     "read_more": False}, (tags, note)
        assert sim_audit.status(items, path, run) == "20 of 20 read. 2 tagged."
    sim_audit.record(3, [LATE], False, replace=True, items=items, path=path, run_dir=run, agent_mistake="NONE")
    assert sim_audit.share(items, path, run)["tagged"] == 3 and sim_audit.share(items, path, run)["read_more"]
    for position in range(21, 31):
        sim_audit.record(position, [LATE], False, items=items, path=path, run_dir=run, agent_mistake="0")
    assert sim_audit.share(items, path, run) == {"read": 30, "of": 30, "tagged": 3, "share": 0.1, "read_more": True}


def test_the_audit_refuses_to_count_a_tagged_entry_without_a_valid_note(tmp_path):
    """A tagged audit entry written without the note, as one from before Dec 24 would be, or with a number that is
    not the agent's, is refused with a count, never read as "none", and the refusal names no conversation."""
    run, path = _made_up_run(tmp_path / "run"), tmp_path / "audit.jsonl"
    items = sim_audit.queue(run)
    for position in range(1, 21):
        sim_audit.record(position, [EARLY] if position < 4 else [], position >= 4, items=items, path=path,
                         run_dir=run, agent_mistake="none" if position < 4 else None)
    assert sim_audit.share(items, path, run)["tagged"] == 3
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for broken, n in (({"agent_mistake": None}, 1), ({"agent_mistake": 1}, 1), ({"agent_mistake": 3}, 1),
                      ({"agent_mistake": "2"}, 1), ({"agent_mistake": 6}, 1)):
        path.write_text("".join(json.dumps({**r, **broken}) + "\n" if i == 0 else json.dumps(r) + "\n"
                                for i, r in enumerate(rows)))
        for read in (lambda: sim_audit.share(items, path, run), lambda: sim_audit.status(items, path, run)):
            with pytest.raises(SystemExit) as e:
                read()
            assert str(e.value) == (f"Refusing: {n} tagged audit entry has no valid note of the agent's first mistake "
                                    "(DEVIATIONS.md, 2026-12-24). Record it again with --replace and "
                                    "--agent-mistake."), broken  # a count, and nothing from the entry
    old = [{k: v for k, v in r.items() if k != "agent_mistake"} for r in rows]  # no note at all, on all three
    path.write_text("".join(json.dumps(r) + "\n" for r in old))
    with pytest.raises(SystemExit, match=r"^Refusing: 3 tagged audit entries have no valid note .* Record them again"):
        sim_audit.share(items, path, run)


def test_the_audit_checks_the_note_at_every_place_not_only_the_first_20(tmp_path):
    """b34: a tagged entry at places 21 to 30 counts as one in the first 20 does, and the share and the status
    refuse a bad note there, with a count, whether those places are read or not."""
    run, path = _made_up_run(tmp_path / "run"), tmp_path / "audit.jsonl"
    items = sim_audit.queue(run)
    for position in range(1, 22):  # 1 to 3 and 21 tagged, each with a sign before the agent's first mistake
        tagged = position < 4 or position == 21
        sim_audit.record(position, [EARLY] if tagged else [], not tagged, items=items, path=path, run_dir=run,
                         agent_mistake="none" if tagged else None)
    assert sim_audit.share(items, path, run) == {"read": 21, "of": 30, "tagged": 4, "share": 4 / 21,
                                                 "read_more": True}
    assert sim_audit.status(items, path, run).startswith("21 of 30 read. Next: 22. More than 2 of the first 20 ")
    gone = object()  # no note at all
    for read_more in (True, False):
        if not read_more:  # 2 of the first 20 tagged: 21 to 30 are not read, and the note at 21 is still checked
            sim_audit.record(3, [], True, replace=True, items=items, path=path, run_dir=run)
            assert sim_audit.share(items, path, run) == {"read": 20, "of": 20, "tagged": 2, "share": 0.1,
                                                         "read_more": False}
            assert sim_audit.status(items, path, run) == "20 of 20 read. 2 tagged."
        rows = path.read_text()
        for note in (gone, None, 1, 3, "2", 6):  # a customer message, a tool result, a string, no such message
            lines = []
            for line in rows.splitlines():
                r = json.loads(line)
                if r["position"] == 21:
                    r.pop("agent_mistake")
                    r.update({} if note is gone else {"agent_mistake": note})
                lines.append(json.dumps(r) + "\n")
            path.write_text("".join(lines))
            for read in (lambda: sim_audit.share(items, path, run), lambda: sim_audit.status(items, path, run)):
                with pytest.raises(SystemExit) as e:
                    read()
                assert str(e.value) == ("Refusing: 1 tagged audit entry has no valid note of the agent's first "
                                        "mistake (DEVIATIONS.md, 2026-12-24). Record it again with --replace and "
                                        "--agent-mistake."), (read_more, note)
            path.write_text(rows)


def test_the_audit_record_command_takes_the_note(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sealed_guard, "_stage", sealed_guard._stage)  # main() installs the guard again
    _made_up_run(tmp_path / "runs" / "v1")
    monkeypatch.setattr(sim_audit, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(sim_audit, "AUDIT_PATH", tmp_path / "audit.jsonl")
    tags = tmp_path / "tags.json"
    tags.write_text(json.dumps([EARLY]))
    for more, why in (([], "needs the agent's first mistake"), (["--agent-mistake", ""], "needs the agent"),
                      (["--agent-mistake", "1"], "Message 1 is not an agent message or tool call"),
                      (["--agent-mistake", "2 4"], "one message number")):
        with pytest.raises(SystemExit, match=why):
            sim_audit.main(["record", "1", "--tags", str(tags), *more])
        assert not (tmp_path / "audit.jsonl").exists()
    with pytest.raises(SystemExit, match="noted only on a conversation with tags"):
        sim_audit.main(["record", "1", "--none", "--agent-mistake", "none"])
    assert sim_audit.main(["record", "1", "--tags", str(tags), "--agent-mistake", "2"]) == 0
    assert sim_audit.main(["record", "2", "--none"]) == 0
    done = sim_audit.entries(tmp_path / "audit.jsonl")
    items = sim_audit.queue(tmp_path / "runs" / "v1")
    assert done[items[0]]["agent_mistake"] == 2 and done[items[1]]["agent_mistake"] is None
    assert capsys.readouterr().out.splitlines() == ["Recorded conversation 1. 1 of 20 read. Next: 2.",
                                                    "Recorded conversation 2. 2 of 20 read. Next: 3."]
