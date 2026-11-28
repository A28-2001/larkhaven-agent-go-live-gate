"""client/ files must agree with each other and with tau2's policy."""

import csv
import re
from pathlib import Path

import pytest

from gate.client_policy import CHANGES, CLIENT_POLICY, TAU2_POLICY, build, placeholders
from gate.coverage import edit_tasks
from gate.runner import main

CHANGES_MD = Path("client/policy_changes.md")
INVENTORY = Path("client/clause_inventory.csv")
EDITS = [c for c in CHANGES if c[0].startswith("E")]


def _added(old: str, new: str) -> str:
    """The sentences an edit adds (the last paragraph after the original text)."""
    return new[len(old):].strip().split("\n\n")[-1]


def _flat(markdown: str) -> str:
    """Policy text without bold marks, list bullets or line breaks."""
    text = markdown.replace("**", "")
    text = re.sub(r"\n\s*-\s+", " ", text)
    return re.sub(r"\s+", " ", text)


def _inventory() -> list[dict]:
    with INVENTORY.open(newline="") as f:
        return list(csv.DictReader(f))


def test_client_policy_is_tau2_policy_plus_the_documented_changes():
    assert CLIENT_POLICY.read_text() == build(TAU2_POLICY.read_text())


def test_each_edit_is_quoted_in_policy_changes_md():
    doc = CHANGES_MD.read_text()
    for edit_id, old, new in EDITS:
        assert f"## {edit_id}." in doc
        assert _added(old, new) in doc, edit_id


def test_each_inventory_clause_is_in_the_policy():
    policy = _flat(CLIENT_POLICY.read_text())
    for row in _inventory():
        for piece in row["text"].split("; "):
            assert piece.strip() in policy, f"{row['clause_id']}: {piece!r}"


def test_each_edit_is_one_clause_in_the_inventory():
    rows = _inventory()
    assert [r["clause_id"] for r in rows] == [f"C{i:02d}" for i in range(1, len(rows) + 1)]
    for edit_id, old, new in EDITS:
        tagged = [r for r in rows if r["edit"] == edit_id]
        assert len(tagged) == 1, edit_id
        assert tagged[0]["text"] == _added(old, new)
        assert tagged[0]["clause_id"] in CHANGES_MD.read_text()
    assert {r["testable"] for r in rows} == {"y", "n"}


def test_placeholders_are_found_and_tau2_has_none():
    assert placeholders("A [CLIENT_NAME] b [TODO] c [CLIENT_NAME]") == ["[CLIENT_NAME]", "[TODO]"]
    text = "x [TODO: fill in] y [N, suggested 5] z [Aakash to confirm] and a [link](https://example.com)"
    assert placeholders(text) == ["[TODO: fill in]", "[N, suggested 5]", "[Aakash to confirm]"]
    assert placeholders(TAU2_POLICY.read_text()) == []


def test_each_edit_is_exercised_by_train_and_test_tasks():
    # v1 must cover every edited clause, and the gate should measure each one.
    lists = edit_tasks()
    assert sorted(lists) == [e[0] for e in EDITS]
    for edit_id, by_split in lists.items():
        assert by_split["train"] and by_split["test"], edit_id


def test_the_client_policy_has_no_placeholders_left():
    assert placeholders(CLIENT_POLICY.read_text()) == []


def test_a_policy_with_placeholders_warns_on_dry_run_and_refuses_to_run(tmp_path, capsys):
    cfg = tmp_path / "client-check.yaml"
    cfg.write_text(
        "run_id: client-check\npurpose: test\nsplit: train\ntask_ids: [0]\n"
        "agent: {model: gemini/gemma-4-31b-it}\nuser: {model: gemini/gemini-3.5-flash-lite}\n"
        "policy_file: tests/fixtures/policy_with_placeholder.md\n"
    )
    assert main([str(cfg), "--dry-run"]) == 0
    assert "still has placeholders: [CLIENT_NAME]" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="still has placeholders"):
        main([str(cfg)])


def test_the_agent_prompt_holds_no_database_ids():
    """PREREG.md section 3: 16 of the 40 test tasks share a customer with a practice task."""
    import json

    from tau2.runner.build import build_text_orchestrator

    from gate import policy_patch
    from gate.runner import build_tau2_config, load_spec, resolve_tasks

    config = build_tau2_config(load_spec(Path("configs/v1.yaml")))
    policy_patch.install(CLIENT_POLICY.read_text())
    prompt = build_text_orchestrator(config, resolve_tasks(config)[0]).agent.system_prompt
    assert CLIENT_POLICY.read_text() in prompt
    db = json.loads(Path("tau2/data/tau2/domains/retail/db.json").read_text())
    ids = set(db["orders"]) | set(db["products"])
    ids |= {v for p in db["products"].values() for v in p["variants"]}
    for user_id, user in db["users"].items():
        ids |= {user_id, user["email"], *user["payment_methods"]}
    assert sorted(i for i in ids if i in prompt) == []
