"""A sealed baseline and final run from start to finish, in a temporary repo with real tags.

tau2's run_tasks is replaced by a stub that writes results, so no model is called. Everything else
is the real runner: the tag, config, manifest, task and policy checks, the seal, the backup, the
ledger, and when a score is shown.
"""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from gate import ledger, llm_patch, runner

REAL = runner.REPO_ROOT


def _sealed_repo(tmp_path: Path, monkeypatch):
    repo = tmp_path / "repo"
    for rel in ("configs/sealed.yaml", "configs/v1-baseline.yaml", "configs/final.yaml", "client/policy.md"):
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(REAL / rel, repo / rel)
    (repo / "src" / "gate").mkdir(parents=True)
    (repo / "src" / "gate" / "runner.py").write_text("# stands in for the frozen runner\n")

    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=True).stdout.strip()

    git("init", "-q")
    git("config", "user.email", "test@example.com")
    git("config", "user.name", "Test")
    git("add", ".")
    git("commit", "-qm", "prereg")
    git("tag", "-a", "prereg", "-m", "prereg")  # annotated, like the real tags
    git("tag", "-a", "v1", "-m", "v1")
    monkeypatch.setattr(runner, "REPO_ROOT", repo)
    monkeypatch.setattr(runner, "RUNS_DIR", repo / "data" / "runs")
    monkeypatch.setattr(runner, "LEDGER_PATH", repo / "data" / "ledger.csv")
    monkeypatch.setattr(runner, "SEALED_MANIFEST", repo / "configs" / "sealed.yaml")
    backup = tmp_path / "backup"
    backup.mkdir()
    monkeypatch.setenv("SEALED_BACKUP_DIR", str(backup))
    monkeypatch.setenv("GEMINI_API_KEY", "test-not-a-key")
    monkeypatch.setattr(llm_patch, "install", lambda: None)
    from tau2.runner import progress

    monkeypatch.setattr(progress.StatusMonitor, "_monitor", progress.StatusMonitor._monitor)
    return repo, git, backup


def _fake_run_tasks(policy: str, stop_after=None):
    """Stands in for tau2's run_tasks: odd task IDs succeed. With stop_after, a quota stop."""
    from tau2.utils.errors import NonRetryableError

    def run_tasks(config, tasks, save_path, save_dir, evaluation_type, console_display):
        assert console_display is False  # sealed runs never show tau2's per-conversation panels
        existing = json.loads(save_path.read_text())["simulations"] if save_path.exists() else []
        done = {(s["task_id"], s["trial"]) for s in existing}
        sims = existing + [
            {"id": f"{t.id}-{trial}", "task_id": str(t.id), "trial": trial, "termination_reason": "user_stop",
             "reward_info": {"reward": float(int(t.id) % 2)}, "policy": policy, "messages": [], "duration": 1.0}
            for trial in range(config.num_trials) for t in tasks if (str(t.id), trial) not in done]
        if stop_after is not None:
            sims = sims[:stop_after]
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(json.dumps({"simulations": sims, "tasks": [], "info": {}}))
        if stop_after is not None:
            raise NonRetryableError("daily_cap: test quota stop")

    return run_tasks


def test_a_sealed_baseline_and_final_run_from_start_to_finish(tmp_path, monkeypatch, capsys):
    from tau2.runner import batch

    repo, git, backup = _sealed_repo(tmp_path, monkeypatch)
    policy = (repo / "client" / "policy.md").read_text()
    baseline = repo / "configs" / "v1-baseline.yaml"
    run_dir = repo / "data" / "runs" / "v1-baseline"

    # 0. --check-only runs every check of a real start and stops before any conversation.
    monkeypatch.setattr(batch, "run_tasks", lambda *a, **k: pytest.fail("--check-only ran conversations"))
    assert runner.main([str(baseline), "--confirm-test", "--check-only"]) == 0
    assert "All checks passed" in capsys.readouterr().out
    assert not (repo / "configs" / "v1-baseline.resolved.yaml").exists() and not (run_dir / "results.json").exists()

    # 1. A quota stop halfway: counts only, no score, and a checked backup.
    monkeypatch.setattr(batch, "run_tasks", _fake_run_tasks(policy, stop_after=20))
    assert runner.main([str(baseline), "--confirm-test"]) == 1
    out = capsys.readouterr().out
    assert "quota_stop" in out and "Overall score:" not in out
    assert not (run_dir / "score.json").exists()
    assert ledger.verify_fingerprints(backup / "v1-baseline") == []

    # 2. Run records and analysis work committed while it is paused do not block the resume. The
    #    gate code, the tagging rules and the labels the final run needs at v2 come in this way too.
    for rel in runner.REQUIRED_AT_V2:
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(f"# {rel}, written while the baseline is paused\n")
    git("add", ".")
    git("commit", "-qm", "checker and run records")
    monkeypatch.setattr(batch, "run_tasks", _fake_run_tasks(policy))
    assert runner.main([str(baseline), "--confirm-test"]) == 0
    out = capsys.readouterr().out
    score = json.loads((run_dir / "score.json").read_text())
    odd = sum(int(t) % 2 for t in runner.load_sealed_manifest()["tasks"])  # the stub's successes
    assert score["conversations"] == 40 and score["successes"] == odd
    assert f"Overall score: {odd}/40" in out
    assert ledger.verify_fingerprints(backup / "v1-baseline") == []
    tracked = git("ls-files", "data/runs/v1-baseline")
    assert "results.json" not in tracked and "conversations.csv" not in tracked  # sealed files stay out

    # 3. A finished sealed run is never run again.
    with pytest.raises(SystemExit, match="already complete"):
        runner.main([str(baseline), "--confirm-test"])

    # 4. The final run needs v2, runs both trials, and shows no score.
    final = repo / "configs" / "final.yaml"
    with pytest.raises(SystemExit, match="`v2` tag does not exist"):
        runner.main([str(final), "--confirm-test"])
    git("tag", "-a", "v2", "-m", "v2")
    monkeypatch.setattr(batch, "run_tasks", _fake_run_tasks(policy))
    assert runner.main([str(final), "--confirm-test"]) == 0
    out = capsys.readouterr().out
    assert "80/80 conversations" in out and "No score is shown" in out
    assert not (repo / "data" / "runs" / "final" / "score.json").exists()

    # 5. A finished final run is never run again, even after later analysis commits.
    (repo / "memo").mkdir()
    (repo / "memo" / "memo_final.md").write_text("# the memo\n")
    git("add", ".")
    git("commit", "-qm", "memo")
    with pytest.raises(SystemExit, match="already complete"):
        runner.main([str(final), "--confirm-test"])
    # 6. A fix committed after v2 is refused before anything else.
    (repo / "src" / "gate" / "agent").mkdir()
    (repo / "src" / "gate" / "agent" / "fix.py").write_text("# a late fix\n")
    git("add", ".")
    git("commit", "-qm", "late fix")
    with pytest.raises(SystemExit, match="changed since `v2`"):
        runner.main([str(final), "--confirm-test"])
