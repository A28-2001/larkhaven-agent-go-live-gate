"""The simulator audit on the v1 practice run (PREREG.md section 8; gate.sim_audit)."""

import random

import pytest

from gate import sim_audit, transcript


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
                           items=items, path=path)
    assert row["tags"][0]["sign"] == "gives_up" and row["rules_version"] == sim_audit.rules_version()
    with pytest.raises(SystemExit, match="already recorded"):
        sim_audit.record(1, [], True, items=items, path=path)
    sim_audit.record(1, [], True, replace=True, items=items, path=path)
    assert sim_audit.entries(path)[items[0]]["tags"] == []


def test_more_than_2_of_the_first_20_tagged_means_20_more(tmp_path):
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
                         items=items, path=path)
    s = sim_audit.share(items, path)
    assert s["tagged"] == 3 and s["read_more"] is True
    assert "20 more are read" in sim_audit.status(items, path)
