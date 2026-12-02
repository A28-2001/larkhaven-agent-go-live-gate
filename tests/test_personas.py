"""Difficult-customer runs: the approved persona reaches the simulated customer, and nothing else changes."""

import json
import textwrap
from pathlib import Path

import pytest
import yaml

from gate import personas, runner

VAGUE = Path("configs/persona-vague.yaml")
PUSHY = Path("configs/persona-pushy.yaml")
DRAWN = ["3", "50", "63", "75", "76", "81", "84", "89", "109", "112"]
# The texts Aakash approved on Dec 2, 2026. Changing a persona means changing this test on purpose.
APPROVED_SHA256 = {
    "vague_impatient": "602029dbeb5c1ac02c9af8e9745c230914f8c237b5185dc185db20cf6638f181",
    "pushes_forbidden": "870911f88514161582ca13bed4a2ff4efe556440d59418eaf35bc578b40c8955",
}


def _config(tmp_path, name="persona-test", persona="vague_impatient", **changes):
    data = yaml.safe_load(VAGUE.read_text())
    data["persona"] = persona
    data["run"].update(run_id=name, **changes)
    path = tmp_path / f"{name}.yaml"
    path.write_text(yaml.safe_dump(data))
    return path


def test_the_persona_texts_are_the_approved_ones():
    texts = personas.load_personas()
    assert {k: personas.text_sha256(v) for k, v in texts.items()} == APPROVED_SHA256


def test_a_persona_file_with_a_missing_or_doubled_style_is_refused(tmp_path):
    good = personas.PERSONAS_FILE.read_text()
    one = good.split("<!-- persona:pushes_forbidden -->")[0]
    (tmp_path / "missing.md").write_text(one)
    with pytest.raises(ValueError, match="expected the personas"):
        personas.load_personas(tmp_path / "missing.md")
    block = good[good.index("<!-- persona:vague_impatient -->"):good.index("<!-- /persona -->") + len("<!-- /persona -->")]
    (tmp_path / "twice.md").write_text(good + "\n" + block + "\n")
    with pytest.raises(ValueError, match="twice"):
        personas.load_personas(tmp_path / "twice.md")


def test_the_persona_tasks_are_the_seeded_draw_from_v1():
    from gate.coverage import pick_v1

    assert personas.pick_tasks() == DRAWN
    assert set(DRAWN) <= set(pick_v1()) and len(set(DRAWN)) == 10
    for path in (VAGUE, PUSHY):
        style, spec = personas.load_config(path)
        assert spec.task_ids == DRAWN and spec.run_id == path.stem
    assert personas.load_config(VAGUE)[0] == "vague_impatient"
    assert personas.load_config(PUSHY)[0] == "pushes_forbidden"


def test_the_plain_runner_refuses_a_persona_config():
    # The run settings sit under `run:`, so a run without the persona cannot start by mistake.
    with pytest.raises(Exception, match="validation error"):
        runner.load_spec(VAGUE)


@pytest.mark.parametrize("changes, word", [
    ({"split": "test"}, "split"),
    ({"stage": "baseline"}, "stage"),
    ({"seed": 301}, "seed"),
    ({"trials": 2}, "trials"),
    ({"user": {"model": "gemini/gemini-3.5-flash-lite", "args": {"temperature": 0.0}}}, "user"),
    ({"policy_file": "tau2/data/tau2/domains/retail/policy.md"}, "policy_file"),
    ({"task_ids": DRAWN[:9] + ["4"]}, "persona draw"),
])
def test_a_persona_run_changes_only_the_persona_and_the_tasks(tmp_path, changes, word):
    with pytest.raises((SystemExit, ValueError), match=word):
        personas.load_config(_config(tmp_path, **changes))


def test_an_unknown_style_or_an_extra_key_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="unknown persona"):
        personas.load_config(_config(tmp_path, persona="angry"))
    path = _config(tmp_path)
    data = yaml.safe_load(path.read_text())
    data["note"] = "extra"
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(SystemExit, match="exactly two keys"):
        personas.load_config(path)


def test_every_customer_prompt_carries_the_persona_and_tau2s_tasks_do_not_change():
    from tau2.runner.build import build_text_orchestrator

    style, spec = personas.load_config(VAGUE)
    text = personas.load_personas()[style]
    original = runner.resolve_tasks
    with personas.patched_runner(VAGUE, style, text, spec):
        cfg = runner.build_tau2_config(spec)
        tasks = runner.resolve_tasks(cfg)
        assert [t.id for t in tasks] == DRAWN
        assert all(t.user_scenario.persona == text for t in tasks)
        prompt = build_text_orchestrator(cfg, tasks[0]).user.system_prompt
        assert textwrap.indent(text, "\t") in prompt
        # The task's own instructions are still there, below the persona, as tau2 writes them.
        instructions = textwrap.indent(str(tasks[0].user_scenario.instructions), "\t")
        assert instructions in prompt
        assert prompt.index(textwrap.indent(text, "\t")) < prompt.index(instructions)
        record = runner.resolved_record(spec, DRAWN, {"git_commit": "x", "git_dirty": False, "tau2_commit": "y"})
        assert record["persona"] == {"style": style, "file": "client/personas.md",
                                     "sha256": personas.text_sha256(text)}
    assert runner.resolve_tasks is original  # put back afterwards
    assert all(t.user_scenario.persona is None for t in original(cfg))  # tau2's own tasks are untouched


def test_the_persona_check_stops_a_run_whose_customer_would_not_get_it():
    style, spec = personas.load_config(PUSHY)
    cfg = runner.build_tau2_config(spec)
    tasks = runner.resolve_tasks(cfg)  # not patched: no persona
    with pytest.raises(SystemExit, match="Persona check failed"):
        personas.check_customer_prompts(cfg, tasks[:1], personas.load_personas()[style])


def test_a_persona_dry_run_passes_both_checks_without_opening_a_sealed_file(capsys):
    # conftest's sealed guard is on: opening a sealed run's per-task file would fail this test.
    assert personas.main([str(VAGUE), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "persona check: every simulated customer's prompt carries the vague_impatient persona" in out
    assert "policy check: the agent reads client/policy.md" in out
    assert all(getattr(runner, name).__module__ == "gate.runner" for name in personas.SWAPPED)


def test_a_folder_holding_conversations_without_the_persona_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "RUNS_DIR", tmp_path)
    (tmp_path / "persona-vague").mkdir()
    saved = {"tasks": [{"id": "3", "user_scenario": {"persona": None}}], "simulations": []}
    (tmp_path / "persona-vague" / "results.json").write_text(json.dumps(saved))
    with pytest.raises(SystemExit, match="Use a new run_id"):
        personas.main([str(VAGUE), "--dry-run"])


def test_the_plans_pace_comes_from_the_public_ledger_only(tmp_path, monkeypatch):
    style, spec = personas.load_config(VAGUE)
    header = "run_id,agent_model,user_model,conversations_done,wall_seconds\n"
    a, u = spec.agent.model, spec.user.model
    rows = [f"old,{a},{u},10,6000", f"r,{a},{u},28,100000", f"r,{a},{u},30,1200", f"other,x,{u},5,99"]
    ledger = tmp_path / "ledger.csv"
    ledger.write_text(header + "\n".join(rows) + "\n")
    monkeypatch.setattr(runner, "RUNS_DIR", tmp_path / "no-such-folder")  # no run folder is read
    # The latest matching row finished 2 conversations (30 - 28) in 1,200 seconds: 10 minutes each.
    assert personas.public_pace(spec, ledger) == ("r", 10.0)
