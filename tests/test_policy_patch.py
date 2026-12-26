"""The run's policy file must reach the agent on tau2's real build path, and the runner must
refuse any run where it would not, or where the run could not be reproduced from a commit."""

import json
import shutil
import subprocess
import uuid
from pathlib import Path

import pytest

from gate import policy_patch, runner
from gate.runner import (build_tau2_config, check_sealed_rerun, git_state, is_tracked, load_spec, main,
                         matches_head, preflight_policy, resolve_tasks, seal_run_dir, untracked_run_files)

TAU2_POLICY = Path("tau2/data/tau2/domains/retail/policy.md")
CLIENT_POLICY = Path("client/policy.md")
V1 = Path("configs/v1.yaml")


@pytest.fixture(autouse=True)
def _restore_tau2_registry():
    yield
    policy_patch.uninstall()


def _real_conversation():
    """Build the first v1 conversation the way tau2's runner does. No model is called."""
    from tau2.runner.build import build_text_orchestrator

    cfg = build_tau2_config(load_spec(V1))
    tasks = resolve_tasks(cfg)
    return cfg, tasks, build_text_orchestrator(cfg, tasks[0])


def test_without_the_patch_tau2_hands_the_agent_its_own_policy():
    # tau2's English binding passes its policy explicitly, which is why the patch must replace it.
    _, _, orch = _real_conversation()
    assert orch.environment.get_policy() == TAU2_POLICY.read_text()


def test_the_agent_of_a_real_conversation_reads_the_client_policy():
    from tau2.runner.helpers import get_info

    client = CLIENT_POLICY.read_text()
    policy_patch.install(client)
    cfg, tasks, orch = _real_conversation()
    assert orch.environment.get_policy() == client
    assert orch.agent.domain_policy.startswith(client)
    assert "Larkhaven" in orch.agent.system_prompt
    assert get_info(cfg, tasks=tasks[:1]).environment_info.policy == client


def test_preflight_passes_with_the_patch_and_stops_a_run_without_it(monkeypatch):
    client = CLIENT_POLICY.read_text()
    cfg = build_tau2_config(load_spec(V1))
    tasks = resolve_tasks(cfg)
    preflight_policy(cfg, tasks, client)
    policy_patch.uninstall()
    monkeypatch.setattr(policy_patch, "install", lambda text: None)  # a patch that does nothing
    with pytest.raises(SystemExit, match="Policy check failed"):
        preflight_policy(cfg, tasks, client)


def test_tau2s_own_policy_is_replaced_and_any_other_is_refused():
    from tau2.registry import registry

    policy_patch.install("client text")
    make = registry.get_env_constructor("retail")
    assert make().get_policy() == "client text"
    assert make(policy=TAU2_POLICY.read_text()).get_policy() == "client text"
    with pytest.raises(ValueError, match="neither its own nor the run's"):
        make(policy="some other policy")


def test_install_twice_then_uninstall_restores_tau2():
    from tau2.domains.retail.environment import get_environment
    from tau2.registry import registry

    policy_patch.install("first policy")
    policy_patch.install("second policy")
    assert registry.get_env_constructor("retail")().get_policy() == "second policy"
    policy_patch.uninstall()
    assert registry.get_env_constructor("retail") is get_environment


def test_empty_policy_is_refused():
    with pytest.raises(ValueError, match="empty"):
        policy_patch.install("  \n")


def test_conversations_with_another_policy_are_listed():
    sims = [
        {"task_id": "1", "trial": 0, "policy": "client"},
        {"task_id": "2", "trial": 0, "policy": "tau2"},
        {"task_id": "3", "trial": 1},
    ]
    assert policy_patch.mismatched_conversations(sims, "client") == ["2/0", "3/1"]


def test_dry_run_checks_that_the_agent_reads_the_policy(capsys):
    assert main([str(V1), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "policy: client/policy.md (sha256 " in out
    assert "policy check: the agent reads client/policy.md" in out


# ----------------------------------------------------------------- reproducible from a commit


def test_tracked_files_are_found_in_the_repo_and_the_tau2_submodule():
    assert is_tracked(str(TAU2_POLICY))
    assert is_tracked("configs/smoke.yaml")
    assert not is_tracked("client/no-such-policy.md")


def test_matches_head_compares_the_file_with_its_commit():
    assert matches_head(str(TAU2_POLICY))
    assert matches_head("configs/smoke.yaml")
    assert not matches_head("client/no-such-policy.md")


def test_an_uncommitted_policy_makes_the_tree_dirty():
    assert git_state("client/no-such-policy.md")["git_dirty"] is True


def test_untracked_files_under_run_folders_make_the_tree_dirty():
    probe = Path("client") / f"untracked-{uuid.uuid4().hex}.md"
    probe.write_text("x")
    try:
        assert str(probe) in untracked_run_files()
        assert git_state()["git_dirty"] is True
        assert str(probe) not in untracked_run_files(allowed=(str(probe),))
    finally:
        probe.unlink()


def _spec_file(tmp_path: Path, extra: str, split: str = "train") -> Path:
    p = tmp_path / "x.yaml"
    p.write_text(f"run_id: x\npurpose: test\nsplit: {split}\n"
                 "agent: {model: gemini/gemma-4-31b-it}\nuser: {model: gemini/gemini-3.5-flash-lite}\n" + extra)
    return p


@pytest.mark.parametrize("bad", ["/tmp/policy.md", "../policy.md", "data/policy.md"])
def test_policy_paths_outside_the_repo_or_under_data_are_refused(tmp_path, bad):
    with pytest.raises(ValueError, match="policy_file"):
        load_spec(_spec_file(tmp_path, f"policy_file: {bad}\n"))


def test_a_bare_string_of_task_ids_is_refused(tmp_path):
    # "31" must not quietly become tasks 3 and 1.
    with pytest.raises(ValueError):
        load_spec(_spec_file(tmp_path, "task_ids: '31'\n"))


def test_a_missing_policy_file_stops_the_run(tmp_path):
    with pytest.raises(SystemExit, match="policy_file not found"):
        main([str(_spec_file(tmp_path, "task_ids: [0]\npolicy_file: client/no-such-policy.md\n")), "--dry-run"])


# ----------------------------------------------------------------- sealed runs


def test_a_sealed_run_folder_keeps_conversations_out_of_git_whatever_its_name():
    run_dir = runner.RUNS_DIR / f"seal-test-{uuid.uuid4().hex[:8]}"
    try:
        seal_run_dir(run_dir)
        rel = run_dir.relative_to(runner.REPO_ROOT)

        def ignored(name: str) -> bool:
            return subprocess.run(["git", "check-ignore", "-q", str(rel / name)], check=False).returncode == 0

        for secret in ("tasks/0.json.gz", "conversations.csv", "results.json", ".results_ab.json", "work/x",
                       "a_file_a_later_version_writes.json"):
            assert ignored(secret), secret
        for public in (".gitignore", "score.json", "tasks.sha256", "run_info.json.gz", "api_stats.jsonl"):
            assert not ignored(public), public
    finally:
        shutil.rmtree(run_dir, ignore_errors=True)


def test_a_sealed_run_is_never_run_again_and_resumes_only_from_its_own_results(tmp_path):
    from gate.runner import STARTED_MARK

    ledger_csv = tmp_path / "ledger.csv"
    ledger_csv.write_text("run_id,status,agent_calls,conversations_done\n"
                          "halfway,quota_stop,40,6\nfinished,complete,90,9\n")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    results = run_dir / "results.json"
    no_config = tmp_path / "none.resolved.yaml"
    check_sealed_rerun("new", results, no_config, ledger_csv)
    with pytest.raises(SystemExit, match="already complete"):
        check_sealed_rerun("finished", results, no_config, ledger_csv)
    ledger_csv.write_text(ledger_csv.read_text() + "shut,closed,90,9\nbroken,policy_mismatch,90,9\n"
                          "lazy,crashed+unfrozen_code,10,1\nearly,crashed,0,0\n")
    with pytest.raises(SystemExit, match="already closed"):
        check_sealed_rerun("shut", results, no_config, ledger_csv)
    for void in ("broken", "lazy"):  # a void sealed run is never resumed (PREREG.md section 3)
        with pytest.raises(SystemExit, match="is void"):
            check_sealed_rerun(void, results, no_config, ledger_csv)
    with pytest.raises(SystemExit, match="missing"):
        check_sealed_rerun("halfway", results, no_config, ledger_csv)
    # A crash before the first conversation ran nothing, so the run may start again.
    check_sealed_rerun("early", results, no_config, ledger_csv)
    # Ctrl+C makes tau2 exit before the ledger row is written, but the first conversation wrote the mark.
    (run_dir / STARTED_MARK).write_text("2026-11-28T00:00:00+00:00\n")
    with pytest.raises(SystemExit, match="missing"):
        check_sealed_rerun("early", results, no_config, ledger_csv)
    (run_dir / STARTED_MARK).unlink()
    # The backup copy also shows a start, so a lost run folder is never rerun.
    backup = tmp_path / "backup"
    (backup / "early").mkdir(parents=True)
    (backup / "early" / "results.json").write_text("{}")
    with pytest.raises(SystemExit, match="Restore the run folder"):
        check_sealed_rerun("early", results, no_config, ledger_csv, backup_root=backup)
    # A Ctrl+C in the first invocation: the run folder is lost, and the backup holds only the mark.
    (backup / "early" / "results.json").unlink()
    (backup / "early" / STARTED_MARK).write_text("2026-11-28T00:00:00+00:00\n")
    with pytest.raises(SystemExit, match="missing"):
        check_sealed_rerun("early", results, no_config, ledger_csv, backup_root=backup)
    ledger_csv.write_text(ledger_csv.read_text().replace("early,crashed,0,0", "early,crashed,0,0\n"))
    with ledger_csv.open("a") as f:  # a row that shows only infrastructure errors also proves a start
        f.write("errs,incomplete,0,0\n")
    ledger_csv.write_text(ledger_csv.read_text().replace("run_id,status,agent_calls,conversations_done",
                                                         "run_id,status,agent_calls,conversations_done,infra_errors"))
    ledger_csv.write_text(ledger_csv.read_text().replace("errs,incomplete,0,0", "errs,incomplete,0,0,3"))
    with pytest.raises(SystemExit, match="missing"):
        check_sealed_rerun("errs", results, no_config, ledger_csv)
    results.write_text("{}")
    check_sealed_rerun("halfway", results, no_config, ledger_csv)
    check_sealed_rerun("early", results, no_config, ledger_csv, backup_root=backup)


def _manifest(tasks=("5", "9"), policy="client/policy.md", sha="abc"):
    return {"tasks": list(tasks), "policy_file": policy, "policy_sha256": sha, "tasks_sha256": "t",
            "trials": {"baseline": 1, "final": 2}, "seed": 300, "max_steps": 200, "max_errors": 10,
            "max_retries": 2, "retry_delay": 30, "max_concurrency": 1, "tau2_commit": "c",
            "agent": {"model": "gemini/gemma-4-31b-it"}, "user": {"model": "gemini/gemini-3.5-flash-lite"}}


def _sealed_spec(tmp_path, stage="stage: baseline\n", extra=""):
    return load_spec(_spec_file(tmp_path, f"policy_file: client/policy.md\n{stage}{extra}", split="test"))


def test_a_stage_is_only_for_test_split_runs(tmp_path):
    with pytest.raises(ValueError, match="stage is only for"):
        load_spec(_spec_file(tmp_path, "stage: final\n"))


def test_runs_on_sealed_tasks_are_sealed_whatever_the_split(tmp_path):
    train = load_spec(_spec_file(tmp_path, "policy_file: client/policy.md\n"))
    assert runner.is_sealed_run(train, ["5"], _manifest())
    assert not runner.is_sealed_run(train, ["3"], _manifest())
    assert not runner.is_sealed_run(train, ["5"], None)
    assert runner.is_sealed_run(_sealed_spec(tmp_path), ["3"], None)  # the test split is always sealed


def test_a_sealed_run_needs_the_committed_manifest_its_tasks_its_policy_and_a_stage(tmp_path, monkeypatch):
    spec = _sealed_spec(tmp_path)
    with pytest.raises(SystemExit, match="sealed.yaml is missing"):
        runner.check_sealed_setup(spec, ["5"], "abc", None, "t")
    monkeypatch.setattr(runner, "matches_head", lambda path, local_bytes=None: True)
    with pytest.raises(SystemExit, match="not sealed: 3"):
        runner.check_sealed_setup(spec, ["5", "3"], "abc", _manifest(), "t", "c")
    with pytest.raises(SystemExit, match="not the one pinned"):
        runner.check_sealed_setup(spec, ["5", "9"], "other-sha", _manifest(), "t", "c")
    with pytest.raises(SystemExit, match="tasks_sha256"):
        runner.check_sealed_setup(spec, ["5", "9"], "abc", _manifest(), "other tasks")
    with pytest.raises(SystemExit, match="tau2 is not at the commit"):
        runner.check_sealed_setup(spec, ["5", "9"], "abc", _manifest(), "t", "another tau2")
    with pytest.raises(SystemExit, match="set stage"):
        runner.check_sealed_setup(_sealed_spec(tmp_path, stage=""), ["5", "9"], "abc", _manifest(), "t", "c")
    runner.check_sealed_setup(spec, ["5", "9"], "abc", _manifest(), "t", "c")


def test_a_sealed_run_runs_every_sealed_task_with_the_pinned_trials_models_and_settings(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "matches_head", lambda path, local_bytes=None: True)
    spec = _sealed_spec(tmp_path)
    with pytest.raises(SystemExit, match="Missing: 9"):
        runner.check_sealed_setup(spec, ["5"], "abc", _manifest(), "t", "c")
    with pytest.raises(SystemExit, match="trial"):
        runner.check_sealed_setup(_sealed_spec(tmp_path, extra="trials: 2\n"), ["5", "9"], "abc", _manifest(), "t", "c")
    final = _sealed_spec(tmp_path, stage="stage: final\n", extra="trials: 2\n")
    runner.check_sealed_setup(final, ["5", "9"], "abc", _manifest(), "t", "c")
    with pytest.raises(SystemExit, match="seed differ"):
        runner.check_sealed_setup(_sealed_spec(tmp_path, extra="seed: 1\n"), ["5", "9"], "abc", _manifest(), "t", "c")
    with pytest.raises(SystemExit, match="max_retries differ"):
        runner.check_sealed_setup(_sealed_spec(tmp_path, extra="max_retries: 5\n"), ["5", "9"], "abc",
                                  _manifest(), "t", "c")
    hotter = _manifest()
    hotter["agent"] = {"model": "gemini/gemma-4-31b-it", "args": {"temperature": 0.7}}
    with pytest.raises(SystemExit, match="agent differ"):
        runner.check_sealed_setup(spec, ["5", "9"], "abc", hotter, "t", "c")


def test_the_committed_manifest_matches_the_sealed_configs():
    manifest = runner.load_sealed_manifest()
    assert manifest["tasks"] == [str(t) for t in sorted(int(x) for x in manifest["tasks"])]
    assert manifest["policy_sha256"] == runner.sha256(runner.REPO_ROOT / manifest["policy_file"])
    assert manifest["tau2_commit"] == runner.TAU2_PINNED
    for run_id in ("v1-baseline", "final"):
        spec = load_spec(Path("configs") / f"{run_id}.yaml")
        loaded = resolve_tasks(build_tau2_config(spec))
        tasks = [str(t.id) for t in loaded]
        monkey = runner.matches_head
        try:
            runner.matches_head = lambda path, local_bytes=None: True
            runner.check_sealed_setup(spec, tasks, manifest["policy_sha256"], manifest, runner.tasks_digest(loaded),
                                     runner.git_state()["tau2_commit"])
        finally:
            runner.matches_head = monkey
        assert runner.is_sealed_run(spec, tasks, manifest)


def test_the_backup_folder_must_be_set_exist_and_sit_outside_the_repo(tmp_path):
    with pytest.raises(SystemExit, match="set SEALED_BACKUP_DIR"):
        runner.check_backup_dir(None)
    with pytest.raises(SystemExit, match="does not exist"):
        runner.check_backup_dir(str(tmp_path / "nope"))
    with pytest.raises(SystemExit, match="outside the repo"):
        runner.check_backup_dir(str(runner.REPO_ROOT / "data"))
    assert runner.check_backup_dir(str(tmp_path)) == tmp_path


def test_the_backup_copy_is_checked_against_the_fingerprints(tmp_path):
    import gzip
    import hashlib

    from gate import ledger

    run_dir = tmp_path / "runs" / "v1-baseline"
    (run_dir / "tasks").mkdir(parents=True)
    text = '{"run_id": "v1-baseline"}'
    with gzip.open(run_dir / "tasks" / "5.json.gz", "wt", encoding="utf-8") as f:
        f.write(text)
    ledger.write_fingerprints(run_dir, {"tasks/5.json.gz": hashlib.sha256(text.encode()).hexdigest()})
    backup = tmp_path / "backup"
    backup.mkdir()
    assert runner.backup_sealed_run(run_dir, backup) == 1
    assert (backup / "v1-baseline" / "tasks" / "5.json.gz").exists()
    (backup / "v1-baseline" / "tasks.sha256").write_text("0" * 64 + "  tasks/5.json.gz\n")
    (run_dir / "tasks.sha256").write_text("0" * 64 + "  tasks/5.json.gz\n")
    with pytest.raises(RuntimeError, match="does not match"):
        runner.backup_sealed_run(run_dir, backup)


def test_the_baseline_needs_the_v1_tag():
    # No v1 tag exists yet, so no sealed baseline can start.
    spec = runner.RunSpec.model_validate({
        "run_id": "b", "purpose": "t", "split": "test", "stage": "baseline",
        "agent": {"model": "gemini/gemma-4-31b-it"}, "user": {"model": "gemini/gemini-3.5-flash-lite"}})
    if subprocess.run(["git", "tag", "--list", "v1"], capture_output=True, text=True).stdout.strip():
        pytest.skip("the v1 tag exists")
    with pytest.raises(SystemExit, match="`v1` tag does not exist"):
        runner.check_sealed_stage(spec)


def test_a_sealed_run_config_must_be_its_committed_file(tmp_path):
    with pytest.raises(SystemExit, match="must be configs/v1-baseline.yaml"):
        runner.check_sealed_config(tmp_path / "v1-baseline.yaml", "v1-baseline")
    probe = Path("configs") / f"seal-config-{uuid.uuid4().hex[:8]}.yaml"
    probe.write_text("run_id: x\n")
    try:
        with pytest.raises(SystemExit, match="differs from the last commit"):
            runner.check_sealed_config(probe, probe.stem)
    finally:
        probe.unlink()


def test_a_config_outside_the_repo_is_in_no_commit(tmp_path):
    assert runner.repo_relative(tmp_path / "x.yaml") is None
    assert runner.repo_relative(Path("configs/v1.yaml")) == "configs/v1.yaml"


def test_runs_show_counts_but_no_scores(monkeypatch):
    """Every run, sealed or labeled or not (DEVIATIONS.md, 2026-12-04)."""
    import threading
    from types import SimpleNamespace

    from tau2.runner import progress

    monkeypatch.setattr(progress.StatusMonitor, "_monitor", progress.StatusMonitor._monitor)
    runner.quiet_tau2_progress()
    printed = []
    monkeypatch.setattr(progress.ConsoleDisplay.console, "print", lambda text, *a, **k: printed.append(str(text)))
    waits = iter([False, True])
    monitor = SimpleNamespace(_stop_event=SimpleNamespace(wait=lambda timeout: next(waits)), _lock=threading.Lock(),
                              running_tasks={"5-0": object()}, completed_count=3, total_count=40,
                              rewards=[1.0, 0.0, 1.0], total_reward=2.0)
    progress.StatusMonitor._monitor(monitor)
    assert printed == ["Status: 3/40 complete (no scores shown)."]


def test_the_backup_copy_of_the_raw_results_holds_no_key(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "FAKEKEY-for-a-test-0002")
    run_dir = tmp_path / "v1-baseline"
    run_dir.mkdir()
    raw = '{"error_traceback": "GET https://x.test/m?key=FAKEKEY-for-a-test-0002&alt=sse"}'
    (run_dir / "results.json").write_text(raw)
    backup = tmp_path / "backup"
    backup.mkdir()
    runner.backup_sealed_run(run_dir, backup)
    copied = (backup / "v1-baseline" / "results.json").read_text()
    assert "FAKEKEY" not in copied and "key=[redacted]" in copied
    assert (run_dir / "results.json").read_text() == raw  # the file tau2 resumes from is left alone
    # A copy that fails part way (here a dangling link) still never writes the raw text.
    (run_dir / "a-broken-link").symlink_to(tmp_path / "nowhere")
    (run_dir / runner.LOCK_FILE).write_text("")
    shutil.rmtree(backup / "v1-baseline")
    with pytest.raises(shutil.Error):
        runner.backup_sealed_run(run_dir, backup)
    assert "FAKEKEY" not in (backup / "v1-baseline" / "results.json").read_text()
    assert not (backup / "v1-baseline" / runner.LOCK_FILE).exists()


def test_the_agent_comes_from_the_fix_folder():
    from tau2.registry import registry

    from gate import agent

    assert build_tau2_config(load_spec(Path("configs/v1.yaml"))).agent == agent.AGENT
    assert registry.get_agent_factory(agent.AGENT) is not None


def test_tau2_must_read_the_pinned_data_folder(monkeypatch, tmp_path):
    from tau2.utils import utils as tau2_utils

    runner.check_tau2_data_dir()
    monkeypatch.setattr(tau2_utils, "DATA_DIR", tmp_path)  # as if TAU2_DATA_DIR were set in .env
    with pytest.raises(SystemExit, match="TAU2_DATA_DIR"):
        runner.check_tau2_data_dir()


def test_tau2_never_logs_each_reward():
    assert build_tau2_config(load_spec(V1)).log_level == "ERROR"


def test_a_sealed_run_may_load_only_frozen_gate_modules():
    from types import SimpleNamespace

    gate = runner.REPO_ROOT / "src" / "gate"
    loaded = [SimpleNamespace(__file__=str(gate / "runner.py")),
              SimpleNamespace(__file__=str(gate / "agent" / "fix.py")),
              SimpleNamespace(__file__=str(runner.REPO_ROOT / "tau2" / "x.py")), SimpleNamespace()]
    assert runner.unfrozen_gate_modules(loaded) == []
    loaded.append(SimpleNamespace(__file__=str(gate / "prompt_fix.py")))
    assert runner.unfrozen_gate_modules(loaded) == ["src/gate/prompt_fix.py"]


def _ledger(path: Path, rows: list[tuple[str, str, str]]) -> Path:
    path.write_text("timestamp_utc,run_id,status\n" + "".join(f"{a},{b},{c}\n" for a, b, c in rows))
    return path


def _attempts(run_dir: Path, lines: list[tuple[str, str, int, bool]]) -> None:
    """attempts.jsonl lines: (utc, task_id, trial, stop) for failed attempts, each after its start line."""
    import json

    with (run_dir / "attempts.jsonl").open("w") as f:
        for utc, task, trial, stop in lines:
            who = {"invocation": "i", "task_id": task, "trial": trial, "attempt": 1}
            f.write(json.dumps({"event": "start", "utc": utc, **who}) + "\n")
            f.write(json.dumps({"event": "fail", "utc": utc, **who, "stop": stop, "error_type": "X", "error": ""}) + "\n")


def _close_case(tmp_path: Path):
    import json

    results = tmp_path / "results.json"
    sims = [{"task_id": "5", "trial": 0, "termination_reason": "user_stop"},
            {"task_id": "9", "trial": 0, "termination_reason": "infrastructure_error"}]
    results.write_text(json.dumps({"simulations": sims}))
    return results, sims


def test_an_unfinished_conversation_closes_only_after_it_failed_on_three_days(tmp_path):
    import json

    results, sims = _close_case(tmp_path)
    _attempts(tmp_path, [("2026-12-01T10:00:00+00:00", "9", 0, False), ("2026-12-02T10:00:00+00:00", "9", 0, False)])
    with pytest.raises(SystemExit, match="1 of the 1 unfinished conversation"):
        runner.unfinished_to_close(2, results)
    _attempts(tmp_path, [("2026-12-01T10:00:00+00:00", "9", 0, False), ("2026-12-02T10:00:00+00:00", "9", 0, False),
                         ("2026-12-04T10:00:00+00:00", "9", 0, False)])
    assert runner.unfinished_to_close(2, results) == 1
    with pytest.raises(SystemExit, match="only 2 of 3"):
        runner.unfinished_to_close(3, results)
    sims[1]["termination_reason"] = "agent_stop"
    results.write_text(json.dumps({"simulations": sims}))
    with pytest.raises(SystemExit, match="every conversation finished"):
        runner.unfinished_to_close(2, results)


def test_quota_stops_and_interrupts_are_not_failure_days(tmp_path):
    results, _ = _close_case(tmp_path)
    _attempts(tmp_path, [("2026-12-01T10:00:00+00:00", "9", 0, True), ("2026-12-02T10:00:00+00:00", "9", 0, True),
                         ("2026-12-03T10:00:00+00:00", "9", 0, False)])
    with pytest.raises(SystemExit, match="fewer than 3 different days"):
        runner.unfinished_to_close(2, results)


def test_a_conversation_first_reached_late_gets_its_own_three_days(tmp_path):
    """Critique round 4: the run started on 3 days, but conversation 9 first failed on the third."""
    results, _ = _close_case(tmp_path)
    _attempts(tmp_path, [("2026-12-03T10:00:00+00:00", "9", 0, False), ("2026-12-03T11:00:00+00:00", "9", 0, False)])
    runner.check_not_closable(2, results)  # resuming is still allowed
    with pytest.raises(SystemExit, match="Refusing to close"):
        runner.unfinished_to_close(2, results)


def test_the_three_days_are_the_days_each_invocation_started(tmp_path):
    ledger_csv = tmp_path / "l.csv"
    # The third invocation ends at 01:00 on Dec 3 after 4 hours, so it started on Dec 2.
    ledger_csv.write_text("timestamp_utc,run_id,status,wall_seconds\n"
                          "2026-12-01T10:00:00+00:00,b,incomplete,3600\n"
                          "2026-12-02T20:00:00+00:00,b,incomplete,3600\n"
                          "2026-12-03T01:00:00+00:00,b,incomplete,14400\n"
                          "2026-12-05T01:00:00+00:00,other,incomplete,10\n")
    assert runner.run_start_days("b", ledger_csv) == {"2026-12-01", "2026-12-02"}


def test_a_sealed_run_that_may_be_closed_is_not_resumed(tmp_path):
    results, _ = _close_case(tmp_path)
    _attempts(tmp_path, [("2026-12-01T10:00:00+00:00", "9", 0, False), ("2026-12-02T10:00:00+00:00", "9", 0, False)])
    runner.check_not_closable(2, results)  # a third day may still resume
    _attempts(tmp_path, [("2026-12-01T10:00:00+00:00", "9", 0, False), ("2026-12-02T10:00:00+00:00", "9", 0, False),
                         ("2026-12-04T10:00:00+00:00", "9", 0, False)])
    with pytest.raises(SystemExit, match="Refusing to resume: 1 conversation"):
        runner.check_not_closable(2, results)


def test_one_runner_per_run_folder(tmp_path):
    with runner.run_lock(tmp_path / "v1", "v1"):
        with pytest.raises(SystemExit, match="another runner is already running v1"):
            with runner.run_lock(tmp_path / "v1", "v1"):
                pass
    with runner.run_lock(tmp_path / "v1", "v1"):  # freed when the first runner ends
        pass


# ----------------------------------------------------------------- tags, in a real temporary repo


from v2_contents import approved_row, deviations  # noqa: E402


def _repo(tmp_path: Path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=True).stdout.strip()

    git("init", "-q")
    git("config", "user.email", "test@example.com")
    git("config", "user.name", "Test")
    for rel in ("src/gate/runner.py", "configs/sealed.yaml", "configs/v1-baseline.yaml", "configs/final.yaml",
                "client/policy.md"):
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(f"{rel}\n")
    git("add", ".")
    git("commit", "-qm", "prereg")
    git("tag", "prereg")
    monkeypatch.setattr(runner, "REPO_ROOT", repo)
    return git


def _commit(git, repo: Path, rel: str, text: str = "changed\n") -> None:
    (repo / rel).parent.mkdir(parents=True, exist_ok=True)
    (repo / rel).write_text(text)
    git("add", rel)
    git("commit", "-qm", f"change {rel}")


def test_the_sealed_list_and_configs_are_frozen_at_the_prereg_tag(tmp_path, monkeypatch):
    git = _repo(tmp_path, monkeypatch)
    repo = runner.REPO_ROOT
    runner.check_manifest_since_prereg()
    runner.check_sealed_config(repo / "configs" / "final.yaml", "final")
    _commit(git, repo, "configs/final.yaml")
    with pytest.raises(SystemExit, match="changed after the `prereg` tag"):
        runner.check_sealed_config(repo / "configs" / "final.yaml", "final")
    _commit(git, repo, "configs/sealed.yaml")
    with pytest.raises(SystemExit, match="changed after the `prereg` tag"):
        runner.check_manifest_since_prereg()


def test_analysis_commits_do_not_block_a_sealed_run_but_run_code_does(tmp_path, monkeypatch):
    git = _repo(tmp_path, monkeypatch)
    repo = runner.REPO_ROOT
    git("tag", "v1")
    spec = runner.RunSpec.model_validate({
        "run_id": "v1-baseline", "purpose": "t", "split": "test", "stage": "baseline",
        "agent": {"model": "gemini/gemma-4-31b-it"}, "user": {"model": "gemini/gemini-3.5-flash-lite"}})
    start = git("rev-parse", "HEAD")
    resolved = repo / "configs" / "v1-baseline.resolved.yaml"
    resolved.write_text(f"run_id: v1-baseline\ngit_commit: {start}\n")
    # Phase 3 work and run records may be committed while the baseline is paused.
    _commit(git, repo, "src/gate/said_vs_did.py")
    _commit(git, repo, "client/coverage_matrix.csv")
    _commit(git, repo, "data/ledger.csv")
    runner.check_sealed_stage(spec, ledger_path=tmp_path / "none.csv")
    runner.check_resume_code(resolved)
    # A fix, or a change to the runner, may not.
    _commit(git, repo, "src/gate/agent/fix.py")
    with pytest.raises(SystemExit, match="changed since `v1`"):
        runner.check_sealed_stage(spec, ledger_path=tmp_path / "none.csv")
    with pytest.raises(SystemExit, match="changed since this sealed run started"):
        runner.check_resume_code(resolved)


def _final_spec():
    return runner.RunSpec.model_validate({
        "run_id": "final", "purpose": "t", "split": "test", "stage": "final", "trials": 2,
        "agent": {"model": "gemini/gemma-4-31b-it"}, "user": {"model": "gemini/gemini-3.5-flash-lite"}})


def _v2_files(git, repo: Path) -> None:
    from v2_contents import write_v2_files

    write_v2_files(repo)
    git("add", ".")
    git("commit", "-qm", "the files the final run needs at v2")


def test_the_final_run_needs_a_finished_baseline_of_every_sealed_task(tmp_path, monkeypatch):
    git = _repo(tmp_path, monkeypatch)
    repo = runner.REPO_ROOT
    git("tag", "v1")
    _v2_files(git, repo)
    git("tag", "v2")
    spec = _final_spec()
    manifest = _manifest()
    record = repo / "configs" / "v1-baseline.resolved.yaml"
    every = "run_id: v1-baseline\nstage: baseline\nsplit: test\ntask_ids: ['5', '9']\ntrials: 1\n"
    record.write_text(every)
    ledger_csv = _ledger(tmp_path / "l.csv", [("2026-12-01T00:00:00+00:00", "v1-baseline", "quota_stop")])
    with pytest.raises(SystemExit, match="no finished sealed baseline"):
        runner.check_sealed_stage(spec, ledger_path=ledger_csv, manifest=manifest)
    ledger_csv = _ledger(tmp_path / "l.csv", [("2026-12-02T00:00:00+00:00", "v1-baseline", "closed")])
    runner.check_sealed_stage(spec, ledger_path=ledger_csv, manifest=manifest)
    record.write_text("run_id: v1-baseline\nstage: baseline\nsplit: test\ntask_ids: ['5']\ntrials: 1\n")
    with pytest.raises(SystemExit, match="no finished sealed baseline"):
        runner.check_sealed_stage(spec, ledger_path=ledger_csv, manifest=manifest)
    # A void baseline counts as run: it is reported as void, and the final run may go ahead.
    record.write_text(every)
    ledger_csv = _ledger(tmp_path / "l.csv", [("2026-12-02T00:00:00+00:00", "v1-baseline", "policy_mismatch")])
    runner.check_sealed_stage(spec, ledger_path=ledger_csv, manifest=manifest)


def test_the_final_run_needs_the_gate_code_and_labels_at_v2_and_fixes_only_in_the_agent_folder(
        tmp_path, monkeypatch):
    git = _repo(tmp_path, monkeypatch)
    repo = runner.REPO_ROOT
    spec = _final_spec()
    none = tmp_path / "none.csv"
    git("tag", "v1")
    git("tag", "v2")
    with pytest.raises(SystemExit, match="must exist at the `v2` tag: src/gate/metrics.py"):
        runner.check_sealed_stage(spec, ledger_path=none, manifest=_manifest())
    git("tag", "-d", "v2")
    _v2_files(git, repo)
    _commit(git, repo, "src/gate/agent/__init__.py", "AGENT = 'fixed_agent'\n")  # a fix: allowed
    _commit(git, repo, "src/gate/runner.py", "# a runner change\n")  # not a fix: must be named
    git("tag", "v2")
    undisclosed = "added between `v1` and `v2`: src/gate/runner.py"
    with pytest.raises(SystemExit, match=undisclosed):
        runner.check_sealed_stage(spec, ledger_path=none, manifest=_manifest())
    # A row written after `v2` is too late.
    _commit(git, repo, "DEVIATIONS.md", deviations(approved_row("A bug fix in `src/gate/runner.py`")))
    with pytest.raises(SystemExit, match=undisclosed):
        runner.check_sealed_stage(spec, ledger_path=none, manifest=_manifest())
    # Only a dated table row approved by Aakash counts, and it must name the file in backticks.
    for text in ("- `src/gate/runner.py`: a bug fix, approved by Aakash.\n",
                 deviations(approved_row("A bug fix in `src/gate/runner.py`", approved="")),
                 deviations(approved_row("A bug fix in src/gate/runner.py.")),
                 deviations(approved_row("A bug fix in `src/gate/runner.py.bak`"))):
        _commit(git, repo, "DEVIATIONS.md", text)
        git("tag", "-f", "v2")
        with pytest.raises(SystemExit, match=undisclosed):
            runner.check_sealed_stage(spec, ledger_path=none, manifest=_manifest())
    _commit(git, repo, "DEVIATIONS.md", deviations(approved_row("A bug fix in `src/gate/runner.py`")))
    git("tag", "-f", "v2")
    with pytest.raises(SystemExit, match="no finished sealed baseline"):  # past the v1 to v2 check now
        runner.check_sealed_stage(spec, ledger_path=none, manifest=_manifest())
    git("tag", "-d", "v1")
    with pytest.raises(SystemExit, match="the `v1` tag does not exist"):
        runner.check_sealed_stage(spec, ledger_path=none, manifest=_manifest())


def test_a_deviation_written_before_v1_does_not_cover_a_later_change(tmp_path, monkeypatch):
    git = _repo(tmp_path, monkeypatch)
    repo = runner.REPO_ROOT
    spec = _final_spec()
    none = tmp_path / "none.csv"
    _commit(git, repo, "DEVIATIONS.md", deviations(approved_row("A bug fix before v1 in `src/gate/runner.py`")))
    git("tag", "v1")
    _v2_files(git, repo)
    _commit(git, repo, "src/gate/runner.py", "# changed after v1, with no new line\n")
    git("tag", "v2")
    with pytest.raises(SystemExit, match="added between `v1` and `v2`: src/gate/runner.py"):
        runner.check_sealed_stage(spec, ledger_path=none, manifest=_manifest())


def test_the_decision_19_row_lets_the_final_run_take_the_llm_patch_change(tmp_path, monkeypatch):
    """The row in DEVIATIONS.md for Google account errors (2026-12-14), as written, is one the v1 to v2 check takes:
    dated, approved by Aakash with a date, and naming `src/gate/llm_patch.py` in backticks."""
    rows = runner.deviation_rows((runner.REPO_ROOT / "DEVIATIONS.md").read_text())
    row = next(r for r in rows if r.startswith("| 2026-12-14 |") and "Google account errors" in r)
    assert runner.APPROVED_ROW.match(row) and "`src/gate/llm_patch.py`" in row
    git = _repo(tmp_path, monkeypatch)
    repo, spec, none = runner.REPO_ROOT, _final_spec(), tmp_path / "none.csv"
    git("tag", "v1")
    _v2_files(git, repo)
    _commit(git, repo, "src/gate/llm_patch.py", "# Google account errors stop the run\n")
    git("tag", "v2")
    with pytest.raises(SystemExit, match="added between `v1` and `v2`: src/gate/llm_patch.py"):
        runner.check_sealed_stage(spec, ledger_path=none, manifest=_manifest())
    _commit(git, repo, "DEVIATIONS.md", deviations(row))
    git("tag", "-f", "v2")
    with pytest.raises(SystemExit, match="no finished sealed baseline"):  # past the v1 to v2 check now
        runner.check_sealed_stage(spec, ledger_path=none, manifest=_manifest())


def test_the_decision_20_rows_are_ones_the_v1_to_v2_check_takes(tmp_path, monkeypatch):
    """The two rows in DEVIATIONS.md for decision 20 (2026-12-14), as written: dated, approved by Aakash with a
    date, and naming in backticks the files they change. None of those files is run code, so the check needs no
    row for them, and with both rows added it still passes and reads them as new approved rows, in order."""
    rows = runner.deviation_rows((runner.REPO_ROOT / "DEVIATIONS.md").read_text())
    first = [r for r in rows if r.startswith("| 2026-12-14 | Which reviewer verdicts the scores wait for")]
    second = [r for r in rows if r.startswith('| 2026-12-14 | When a successful conversation tagged "gives up early"')]
    assert len(first) == len(second) == 1
    new = first + second
    assert all(runner.APPROVED_ROW.match(r) for r in new)
    changed = ("src/gate/review.py", "src/gate/metrics.py", "docs/simulator_tagging.md")
    assert all(f"`{rel}`" in new[0] for rel in changed)
    assert all(f"`{rel}`" in new[1] for rel in changed[1:])
    assert not set(changed) & set(runner.RUN_FILES)  # scoring code: the score checks it against `v2` itself
    git = _repo(tmp_path, monkeypatch)
    repo, spec, none = runner.REPO_ROOT, _final_spec(), tmp_path / "none.csv"
    git("tag", "v1")
    _v2_files(git, repo)
    for rel in changed:
        _commit(git, repo, rel, f"# {rel}, decision 20\n")
    _commit(git, repo, "DEVIATIONS.md", deviations(*new))
    git("tag", "v2")
    assert runner.new_approved_deviations() == new
    with pytest.raises(SystemExit, match="no finished sealed baseline"):  # past the v1 to v2 check
        runner.check_sealed_stage(spec, ledger_path=none, manifest=_manifest())


def test_the_decision_21_row_is_one_the_v1_to_v2_check_takes(tmp_path, monkeypatch):
    """The row in DEVIATIONS.md for decision 21 (2026-12-14), as written: dated, approved by Aakash with a date,
    naming `src/gate/metrics.py` in backticks, and right after the decision 20 rows. Neither metrics.py nor
    SPEC.md is run code, so the check needs no row for them, and with all three rows added it still passes and
    reads them as new approved rows, in order."""
    rows = runner.deviation_rows((runner.REPO_ROOT / "DEVIATIONS.md").read_text())
    d20 = [r for r in rows if r.startswith(("| 2026-12-14 | Which reviewer verdicts the scores wait for",
                                            '| 2026-12-14 | When a successful conversation tagged "gives up early"'))]
    d21 = [r for r in rows if r.startswith("| 2026-12-14 | Which ledger rows count toward the 7-day rule")]
    assert len(d20) == 2 and len(d21) == 1 and rows.index(d21[0]) == rows.index(d20[1]) + 1
    assert runner.APPROVED_ROW.match(d21[0]) and "`src/gate/metrics.py`" in d21[0]
    changed = ("src/gate/metrics.py", "SPEC.md")
    assert not set(changed) & set(runner.RUN_FILES)
    git = _repo(tmp_path, monkeypatch)
    repo, spec, none = runner.REPO_ROOT, _final_spec(), tmp_path / "none.csv"
    git("tag", "v1")
    _v2_files(git, repo)
    for rel in changed:
        _commit(git, repo, rel, f"# {rel}, decision 21\n")
    _commit(git, repo, "DEVIATIONS.md", deviations(*d20, *d21))
    git("tag", "v2")
    assert runner.new_approved_deviations() == d20 + d21
    with pytest.raises(SystemExit, match="no finished sealed baseline"):  # past the v1 to v2 check
        runner.check_sealed_stage(spec, ledger_path=none, manifest=_manifest())


def test_the_decision_22_row_is_one_the_v1_to_v2_check_takes(tmp_path, monkeypatch):
    """The row in DEVIATIONS.md for decision 22 (2026-12-14), as written: dated, approved by Aakash with a date, and
    right after the decision 21 row. Its command is new code in src/gate/labels.py, which is not run code, so the
    check needs no row naming it, and with all four rows added it still passes and reads them as new approved rows,
    in order."""
    rows = runner.deviation_rows((runner.REPO_ROOT / "DEVIATIONS.md").read_text())
    d20 = [r for r in rows if r.startswith(("| 2026-12-14 | Which reviewer verdicts the scores wait for",
                                            '| 2026-12-14 | When a successful conversation tagged "gives up early"'))]
    d21 = [r for r in rows if r.startswith("| 2026-12-14 | Which ledger rows count toward the 7-day rule")]
    d22 = [r for r in rows if r.startswith("| 2026-12-14 | The judge's agreement with the 50 practice labels")]
    assert len(d20) == 2 and len(d21) == len(d22) == 1 and rows.index(d22[0]) == rows.index(d21[0]) + 1
    assert runner.APPROVED_ROW.match(d22[0]) and "`data/labels/judge_kappa.json`" in d22[0]
    changed = ("src/gate/labels.py", "tests/test_labels.py")
    assert not set(changed) & set(runner.RUN_FILES)
    git = _repo(tmp_path, monkeypatch)
    repo, spec, none = runner.REPO_ROOT, _final_spec(), tmp_path / "none.csv"
    git("tag", "v1")
    _v2_files(git, repo)
    for rel in changed:
        _commit(git, repo, rel, f"# {rel}, decision 22\n")
    _commit(git, repo, "DEVIATIONS.md", deviations(*d20, *d21, *d22))
    git("tag", "v2")
    assert runner.new_approved_deviations() == d20 + d21 + d22
    with pytest.raises(SystemExit, match="no finished sealed baseline"):  # past the v1 to v2 check
        runner.check_sealed_stage(spec, ledger_path=none, manifest=_manifest())


def test_the_decision_23_row_is_one_the_v1_to_v2_check_takes(tmp_path, monkeypatch):
    """The row in DEVIATIONS.md for decision 23 (2026-12-14), as written: dated, approved by Aakash with a date, and
    right after the decision 22 row. It changes the scoring code (src/gate/metrics.py, src/gate/final_labels.py)
    and one line of docs/labeling.md. None of those is run code, so the check needs no row naming them, and with all
    five rows added it still passes and reads them as new approved rows, in order."""
    rows = runner.deviation_rows((runner.REPO_ROOT / "DEVIATIONS.md").read_text())
    d20 = [r for r in rows if r.startswith(("| 2026-12-14 | Which reviewer verdicts the scores wait for",
                                            '| 2026-12-14 | When a successful conversation tagged "gives up early"'))]
    d21 = [r for r in rows if r.startswith("| 2026-12-14 | Which ledger rows count toward the 7-day rule")]
    d22 = [r for r in rows if r.startswith("| 2026-12-14 | The judge's agreement with the 50 practice labels")]
    d23 = [r for r in rows if r.startswith("| 2026-12-14 | What the final score reports about the second look")]
    assert len(d20) == 2 and len(d21) == len(d22) == len(d23) == 1 and rows.index(d23[0]) == rows.index(d22[0]) + 1
    assert runner.APPROVED_ROW.match(d23[0])
    assert d23[0].endswith('Decided by Aakash on Dec 14 ("A for decision 23"). | Aakash, 2026-12-14 |')
    changed = ("src/gate/metrics.py", "src/gate/final_labels.py", "docs/labeling.md")
    assert not set(changed) & set(runner.RUN_FILES)
    git = _repo(tmp_path, monkeypatch)
    repo, spec, none = runner.REPO_ROOT, _final_spec(), tmp_path / "none.csv"
    git("tag", "v1")
    _v2_files(git, repo)
    for rel in changed:
        _commit(git, repo, rel, f"# {rel}, decision 23\n")
    _commit(git, repo, "DEVIATIONS.md", deviations(*d20, *d21, *d22, *d23))
    git("tag", "v2")
    assert runner.new_approved_deviations() == d20 + d21 + d22 + d23
    with pytest.raises(SystemExit, match="no finished sealed baseline"):  # past the v1 to v2 check
        runner.check_sealed_stage(spec, ledger_path=none, manifest=_manifest())


def test_the_money_line_row_is_one_the_v1_to_v2_check_takes(tmp_path, monkeypatch):
    """The row in DEVIATIONS.md for the money line under question 1 (2026-12-15), as written: dated, approved by
    Aakash with a date, and right after the decision 23 row. The line and its question-2 check change
    docs/labeling.md and src/gate/final_labels.py. Neither is run code, so the check needs no row naming them, and
    with all six rows added it still passes and reads them as new approved rows, in order."""
    rows = runner.deviation_rows((runner.REPO_ROOT / "DEVIATIONS.md").read_text())
    d20 = [r for r in rows if r.startswith(("| 2026-12-14 | Which reviewer verdicts the scores wait for",
                                            '| 2026-12-14 | When a successful conversation tagged "gives up early"'))]
    d21 = [r for r in rows if r.startswith("| 2026-12-14 | Which ledger rows count toward the 7-day rule")]
    d22 = [r for r in rows if r.startswith("| 2026-12-14 | The judge's agreement with the 50 practice labels")]
    d23 = [r for r in rows if r.startswith("| 2026-12-14 | What the final score reports about the second look")]
    money = [r for r in rows if r.startswith("| 2026-12-15 | Where a false money claim counts on the final-run form")]
    assert len(d20) == 2 and len(d21) == len(d22) == len(d23) == len(money) == 1 and rows.count(money[0]) == 1
    assert rows.index(money[0]) == rows.index(d23[0]) + 1
    assert runner.APPROVED_ROW.match(money[0])
    assert money[0].endswith('Decided by Aakash on Dec 15 ("Pick A"). | Aakash, 2026-12-15 |')
    changed = ("docs/labeling.md", "src/gate/final_labels.py")
    assert not set(changed) & set(runner.RUN_FILES)
    git = _repo(tmp_path, monkeypatch)
    repo, spec, none = runner.REPO_ROOT, _final_spec(), tmp_path / "none.csv"
    git("tag", "v1")
    _v2_files(git, repo)
    for rel in changed:
        _commit(git, repo, rel, f"# {rel}, the money line and its question-2 check\n")
    _commit(git, repo, "DEVIATIONS.md", deviations(*d20, *d21, *d22, *d23, *money))
    git("tag", "v2")
    assert runner.new_approved_deviations() == d20 + d21 + d22 + d23 + money
    with pytest.raises(SystemExit, match="no finished sealed baseline"):  # past the v1 to v2 check
        runner.check_sealed_stage(spec, ledger_path=none, manifest=_manifest())


# The three rows after the money row (DEVIATIONS.md, 2026-12-15), byte for byte as Aakash approved them.
PL2_ROW = (
    "| 2026-12-15 | When tau2's reviewer runs (PREREG.md section 4; DEVIATIONS.md, 2026-12-04 and "
    "2026-12-14; `docs/labeling.md`, `docs/simulator_tagging.md`, `src/gate/review.py`) | The 2026-12-04 row "
    "on the order of the steps says \"tau2's reviewer runs last\", and so does a sentence in "
    "`src/gate/review.py`. `docs/labeling.md` and `docs/simulator_tagging.md` run it after the second look "
    "and before the scores open. | After the second look is committed and pushed, tau2's user-only reviewer "
    "runs. Its output in `data/review/` is committed and pushed, and only then are the scores opened. This is "
    "the order the two docs give, plus the push of the reviewer's output. The word \"last\" leaves the sentence "
    "in `src/gate/review.py`. | Since 2026-12-14 the scores wait for the reviewer's verdicts on tagged "
    "conversations, so it cannot run last. Its verdicts can take tagged conversations out of the score: in a "
    "made-up example, 6 removals turned NO-GO into GO. Pushing them before the scores open means a later "
    "rerun would show in git. Found in the end-of-phase-4 review (Dec 5, PL2). | Aakash, 2026-12-15 |")

CS1_ROW = (
    "| 2026-12-15 | How a change to a run file is tied to its row (PREREG.md section 3; DEVIATIONS.md, "
    "2026-12-04 and 2026-12-14) | The final run refuses if a run file outside the agent's folder changed "
    "between `v1` and `v2` and no row added in between names it in backticks. The check matches files, not "
    "changes: once a row names a file, any later change to that file passes. | Each commit between `v1` and "
    "`v2` that changes such a file adds, in the same commit, a row that names each of those files in "
    "backticks, so `git log v1..v2` ties every change to its row. The check itself is unchanged. The one "
    "change so far that its own row does not name is in `src/gate/runner.py`: the message it prints when a "
    "Google account error stops the run (Dec 14). It belongs to that day's row on those errors. | Without "
    "this, a second change to a file a row already names would pass the check unseen. Rows added since `v1` "
    "already name three run files. Found in the end-of-phase-4 review (Dec 5, CS1). | Aakash, 2026-12-15 |")

TEMPLATE_ROW = (
    "| 2026-12-15 | The headline, business line and resume templates (SPEC.md sections 10 and 11; "
    '`README.md`, `SPEC.md`) | Headline: "The agent resolved [X]% of 40 held-out tasks (95% CI [L-U]), with '
    'false success claims in [Y] of the 40". Business line: "[N] in every 1,000 customers were told [action] '
    'happened when it did not", with no upper bound. Resume bullet: the code checker "found false success '
    'claims in [X]% of conversations", and the agent was "raising held-out task success from [A]% to [B]%". | '
    'Headline: "[S] of [N] final-run chats succeeded", with the 95% range against the 65% floor, then pass^2 '
    'against 60%, false "done" claims by task, and critical failures, each against its limit of 0, in the '
    "same words in `README.md` and `SPEC.md`. The business line always gives its 95% upper bound. The resume "
    "bullet credits Aakash's blind labels, with the checker as a second opinion, and gives the change from "
    "the v1 baseline with its 95% range. | The old headline called a share of 80 chats a share of 40 tasks, "
    "left out pass^2 and critical failures, and used \"resolved\", already a label question's name. With none "
    "in 80 chats the 95% upper bound is about 46 in 1,000, so a bare zero would overstate. Aakash's labels "
    "decide false success since Dec 3. The new words went in on Dec 8 (commit 5ae6763), but this row, drafted "
    "on Dec 5, was never added. Found in the end-of-phase-4 review (Dec 5, C2 and C3). | Aakash, 2026-12-15 |")


def test_the_three_rows_after_the_money_row_are_ones_the_v1_to_v2_check_takes(tmp_path, monkeypatch):
    """The three rows in DEVIATIONS.md for when tau2's reviewer runs (PL2), how a change to a run file is tied to its
    row (CS1), and the headline, business line and resume templates (2026-12-15), as written: dated, approved by
    Aakash with a date, and each on the line right after the one before it, from the money row on. The edits that
    come with them, to src/gate/review.py and src/gate/final_labels.py, change no run file. The one run file the
    rows name, `src/gate/runner.py`, rows dated 2026-12-04 already name, and those came after `v1` too (tagged
    Nov 30), so the per-file check takes nothing it did not take before. With all nine rows added it still passes
    and reads them as new approved rows, in order."""
    text = (runner.REPO_ROOT / "DEVIATIONS.md").read_text()
    rows = runner.deviation_rows(text)
    d20 = [r for r in rows if r.startswith(("| 2026-12-14 | Which reviewer verdicts the scores wait for",
                                            '| 2026-12-14 | When a successful conversation tagged "gives up early"'))]
    d21 = [r for r in rows if r.startswith("| 2026-12-14 | Which ledger rows count toward the 7-day rule")]
    d22 = [r for r in rows if r.startswith("| 2026-12-14 | The judge's agreement with the 50 practice labels")]
    d23 = [r for r in rows if r.startswith("| 2026-12-14 | What the final score reports about the second look")]
    money = [r for r in rows if r.startswith("| 2026-12-15 | Where a false money claim counts on the final-run form")]
    six = d20 + d21 + d22 + d23 + money
    three = [r for start in ("| 2026-12-15 | When tau2's reviewer runs (",
                             "| 2026-12-15 | How a change to a run file is tied to its row (",
                             "| 2026-12-15 | The headline, business line and resume templates (")
             for r in rows if r.startswith(start)]
    assert len(six) == 6 and three == [PL2_ROW, CS1_ROW, TEMPLATE_ROW]
    assert all(rows.count(r) == 1 for r in three)
    at = rows.index(money[0])
    assert [rows.index(r) for r in three] == [at + 1, at + 2, at + 3]
    lines = text.splitlines()  # in the file too, with no line between them
    assert lines[lines.index(money[0]) + 1:lines.index(money[0]) + 4] == three
    assert all(runner.APPROVED_ROW.match(r) and r.endswith("| Aakash, 2026-12-15 |") for r in three)
    changed = ("src/gate/review.py", "src/gate/final_labels.py")
    assert not set(changed) & set(runner.RUN_FILES)

    def named(new_rows):  # the run files whose change the per-file check takes, given these new rows
        return {p for p in runner.RUN_FILES if any(f"`{p}`" in r for r in new_rows)}

    dec4 = [r for r in rows if r.startswith("| 2026-12-04 |") and runner.APPROVED_ROW.match(r)]
    assert named(three) == {"src/gate/runner.py"} and "src/gate/runner.py" in named(dec4)
    assert named(dec4 + six + three) == named(dec4 + six)
    git = _repo(tmp_path, monkeypatch)
    repo, spec, none = runner.REPO_ROOT, _final_spec(), tmp_path / "none.csv"
    git("tag", "v1")
    _v2_files(git, repo)
    for rel in changed:
        _commit(git, repo, rel, f"# {rel}, the word last leaves\n")
    _commit(git, repo, "DEVIATIONS.md", deviations(*six, *three))
    git("tag", "v2")
    assert runner.new_approved_deviations() == six + three
    with pytest.raises(SystemExit, match="no finished sealed baseline"):  # past the v1 to v2 check
        runner.check_sealed_stage(spec, ledger_path=none, manifest=_manifest())
    # A change to src/gate/runner.py: refused with the six rows alone, and taken by the rows dated 2026-12-04 with the
    # three rows or without them.
    _commit(git, repo, "src/gate/runner.py", "# a runner change\n")
    for new_rows, outcome in ((six, "added between `v1` and `v2`: src/gate/runner.py"),
                              (dec4 + six, "no finished sealed baseline"),
                              (dec4 + six + three, "no finished sealed baseline")):
        _commit(git, repo, "DEVIATIONS.md", deviations(*new_rows))
        git("tag", "-f", "v2")
        assert runner.new_approved_deviations() == new_rows
        with pytest.raises(SystemExit, match=outcome):
            runner.check_sealed_stage(spec, ledger_path=none, manifest=_manifest())


# The row for locking the scores (DEVIATIONS.md, 2026-12-18), byte for byte as Aakash approved its words on Dec 24.
LOCK_ROW = (
    "| 2026-12-18 | The scores open once, the way kappa did (PREREG.md sections 5 and 7; DEVIATIONS.md, "
    "2026-12-15; `docs/labeling.md`, `src/gate/final_labels.py`, `src/gate/metrics.py`, `src/gate/runner.py`) | "
    "After the scores open, a second look can still be recorded and pushed, the checker can run again, and "
    "`gate.metrics final` can run again. Each run of the scores overwrites `data/results/final.json`, which does "
    "not record the commit or the files it read. The `v2` checks read the tag wherever it points at scoring time. "
    "| The scores open once. A second look is refused once tau2's reviewer output, `data/review/final.jsonl`, is "
    "on origin/main. The checker runs once on the final run, and its output is committed at once: a second run is "
    "refused once `data/checker/final.jsonl` was ever committed. `gate.metrics final` runs once: it needs its "
    "inputs committed, writes the commit and the SHA-256 of the labels, the checker's output and the reviewer's "
    "output into `data/results/final.json`, prints nothing from the result, and is refused for good once that file "
    "was ever committed. The final run records the commit `v2` points to when it first starts, and the scores are "
    "refused if `v2` points anywhere else. That runner change records a commit, and the run refuses to resume if "
    "`v2` has moved since. Neither changes a conversation. The procedure is kappa's: compute the scores, commit "
    "`final.json` at once, push that commit on Aakash's OK, and only then show the decision. The step that shows "
    "it refuses until `final.json` is on origin/main, and it prints both cross-checks. | Today a redo after the "
    "scores looks exactly like an honest second look. In a made-up run, one new second look recorded after the "
    "scores turned NO-GO into GO. After a hand edit of the first pass and a checker rerun, a made-up NO-GO became "
    "GO with no trace. With the 65% floor edited to 50% and `v2` moved to match, scoring gave GO. The scores "
    "decide GO, so they get kappa's guard. A mistake found after the reviewer's output is pushed goes in the memo "
    "and does not change the result. Found in the end-of-phase review (Dec 18, critique 7: PL2, RS2, CS1, CS2, "
    "CS3). Decided by Aakash on Dec 18 (\"Yes, lock the scores like kappa\"). | Aakash, 2026-12-24 |")


def test_the_scores_lock_row_is_one_the_v1_to_v2_check_takes(tmp_path, monkeypatch):
    """The row for locking the scores (critique 7, B1), as written: dated, approved by Aakash with a date, right
    after the template row, and right before the tag-order row (2026-12-24). Of the files it names, only
    `src/gate/runner.py` is a run file.
    That change goes in the same commit as the row (the 2026-12-15 row, CS1), so `git log v1..v2` ties it to the row,
    and with the row the v1 to v2 check takes it. Without the row it is refused."""
    text = (runner.REPO_ROOT / "DEVIATIONS.md").read_text()
    rows = runner.deviation_rows(text)
    assert rows.count(LOCK_ROW) == 1 and runner.APPROVED_ROW.match(LOCK_ROW)
    assert LOCK_ROW.endswith('Decided by Aakash on Dec 18 ("Yes, lock the scores like kappa"). | Aakash, 2026-12-24 |')
    lines = text.splitlines()
    at = lines.index(LOCK_ROW)
    assert lines[at - 1] == TEMPLATE_ROW and lines[at + 1] == TAG_ORDER_ROW
    what = LOCK_ROW.split(" | ")[1]
    assert all(f"`{p}`" in what for p in ("docs/labeling.md", "src/gate/final_labels.py", "src/gate/metrics.py",
                                            "src/gate/runner.py"))
    assert {p for p in runner.RUN_FILES if f"`{p}`" in LOCK_ROW} == {"src/gate/runner.py"}
    git = _repo(tmp_path, monkeypatch)
    repo, spec, none = runner.REPO_ROOT, _final_spec(), tmp_path / "none.csv"
    git("tag", "v1")
    _v2_files(git, repo)
    change = "# the final run records where `v2` points\n"
    _commit(git, repo, "src/gate/runner.py", change)  # without its row
    git("tag", "v2")
    with pytest.raises(SystemExit, match="added between `v1` and `v2`: src/gate/runner.py"):
        runner.check_sealed_stage(spec, ledger_path=none, manifest=_manifest())
    git("reset", "-q", "--hard", "HEAD~1")
    (repo / "src" / "gate" / "runner.py").write_text(change)
    (repo / "DEVIATIONS.md").write_text(deviations(LOCK_ROW))
    git("add", "src/gate/runner.py", "DEVIATIONS.md")
    git("commit", "-qm", "lock the scores: the runner change with its row")
    git("tag", "-f", "v2")
    assert runner.new_approved_deviations() == [LOCK_ROW]
    assert git("log", "--format=%s", "v1..v2", "--", "src/gate/runner.py") == git(
        "log", "--format=%s", "v1..v2", "--", "DEVIATIONS.md") == "lock the scores: the runner change with its row"
    with pytest.raises(SystemExit, match="no finished sealed baseline"):  # past the v1 to v2 check
        runner.check_sealed_stage(spec, ledger_path=none, manifest=_manifest())


# The row for the order test (DEVIATIONS.md, 2026-12-24), byte for byte as Aakash approved its words on Dec 24.
TAG_ORDER_ROW = (
    "| 2026-12-24 | How an agent mistake affects a simulator tag (PREREG.md sections 4 and 8; DEVIATIONS.md, "
    "2026-12-13 and 2026-12-14; `docs/simulator_tagging.md`, `src/gate/final_labels.py`, `src/gate/metrics.py`, "
    "`src/gate/sim_audit.py`) | On a failed conversation, a sign is not a tag if an agent mistake comes before it "
    "(2026-12-13). Aakash tags without seeing which conversations failed, and a tag does not say whether the "
    "agent made a mistake, so nothing can apply that rule. A failed conversation with a sign before the agent's "
    "mistake can leave the score. An early quit after an agent mistake is not a tag, so a success like that stays "
    "in the score. | Every sign is tagged, whatever the agent did. On every conversation with a tag, Aakash also "
    "notes the number of the agent message or tool call with the agent's first mistake, or \"none\". The code "
    "applies the outcome later. On a failed conversation, only a sign before the agent's first mistake counts, "
    "and any agent mistake keeps the failure in the score, wherever it comes. A sign that counts still counts "
    "toward the 10% cap. On a successful conversation, the tags count as before, whatever the agent did, so a "
    "success where the customer gives up early after an agent mistake now counts as tagged and leaves the score. "
    "The simulator audit does not use the outcome, so it counts every conversation the way a failed one is "
    "counted. | The 2026-12-13 rule needs the outcome, which the tagger cannot see, and either way of applying it "
    "blind could lean toward GO. In a made-up run, one success where the customer quit early after an agent "
    "mistake decided the result: tagged, it was NO-GO (61 of 79), and not tagged, GO (62 of 80). In another, two "
    "failures with an early sign and a later agent mistake left the score, which lifted pass^2 from 0.5750 "
    "(NO-GO) to 0.6053 (GO). The new rule leans toward NO-GO, with one exception: a success that leaves the score "
    "can lift pass^2 if its task's other trial failed, as any removed success already could. Found in the "
    "end-of-phase review (Dec 18, critique 7: RS1, CL2, M2, M3). Decided by Aakash on Dec 24 (\"note the agent's "
    "first mistake on each tagged chat\"). | Aakash, 2026-12-24 |")


def test_the_tag_order_row_follows_the_scores_lock_row_and_names_no_run_file(tmp_path, monkeypatch):
    """The row for the agent's first mistake (critique 7, B2), as written: dated, approved by Aakash with a date, and
    right after the scores-lock row, with only later rows after it. It names four files, and none is a run file, so
    the v1 to v2 check takes no change it did not take before: with the row added between `v1` and `v2`, it reads the
    row as a new approved row and goes on."""
    text = (runner.REPO_ROOT / "DEVIATIONS.md").read_text()
    rows = runner.deviation_rows(text)
    assert rows.count(TAG_ORDER_ROW) == 1 and runner.APPROVED_ROW.match(TAG_ORDER_ROW)
    assert TAG_ORDER_ROW.startswith("| 2026-12-24 | How an agent mistake affects a simulator tag (")
    assert TAG_ORDER_ROW.endswith('Decided by Aakash on Dec 24 ("note the agent\'s first mistake on each tagged '
                                  'chat"). | Aakash, 2026-12-24 |')
    lines = text.splitlines()
    at = lines.index(TAG_ORDER_ROW)
    end = next(i for i in range(at, len(lines)) if not lines[i].startswith("|"))  # later rows come between
    assert lines[at - 1] == LOCK_ROW and lines[end:end + 2] == ["", "## Flagged tau2 issues (not changed)"]
    what = TAG_ORDER_ROW.split(" | ")[1]
    named = ("docs/simulator_tagging.md", "src/gate/final_labels.py", "src/gate/metrics.py", "src/gate/sim_audit.py")
    assert [p for p in named if f"`{p}`" in what] == list(named)
    assert not {p for p in runner.RUN_FILES if f"`{p}`" in TAG_ORDER_ROW}
    git = _repo(tmp_path, monkeypatch)
    repo, spec, none = runner.REPO_ROOT, _final_spec(), tmp_path / "none.csv"
    git("tag", "v1")
    _v2_files(git, repo)
    _commit(git, repo, "DEVIATIONS.md", deviations(LOCK_ROW, TAG_ORDER_ROW))
    git("tag", "v2")
    assert runner.new_approved_deviations() == [LOCK_ROW, TAG_ORDER_ROW]
    with pytest.raises(SystemExit, match="no finished sealed baseline"):  # past the v1 to v2 check
        runner.check_sealed_stage(spec, ledger_path=none, manifest=_manifest())


@pytest.mark.parametrize("tag", [("tag",), ("tag", "-a", "-m", "v2")], ids=["plain", "annotated"])
def test_the_final_runs_record_holds_where_v2_points_and_a_resume_refuses_if_v2_moved(tmp_path, monkeypatch, tag):
    """DEVIATIONS.md, 2026-12-18 (critique 7, #CS3): at the final run's first start its record holds the commit `v2`
    points to (v2_commit), as its last key, and nothing else in it changes. A resume refuses if `v2` moved since,
    even with every run file the same, and if the record gives no such commit. Other runs' records are as before,
    and their resumes never ask for one. `v2` will be annotated, like `prereg` and `v1`: the record holds the
    commit, never the tag itself, so each step runs with a plain and with an annotated `v2`."""
    import yaml

    git = _repo(tmp_path, monkeypatch)
    repo = runner.REPO_ROOT
    git("tag", "v1")
    state = {"git_commit": git("rev-parse", "HEAD"), "git_dirty": False, "tau2_commit": "y"}
    baseline = runner.RunSpec.model_validate({
        "run_id": "v1-baseline", "purpose": "t", "split": "test", "stage": "baseline",
        "agent": {"model": "gemini/gemma-4-31b-it"}, "user": {"model": "gemini/gemini-3.5-flash-lite"}})
    before = runner.resolved_record(baseline, ["5"], state, "p", "a")
    assert list(before)[-1] == "agent_sha256"
    _v2_files(git, repo)
    git(*tag, "v2")
    v2 = git("rev-parse", "v2^{commit}")
    assert (git("rev-parse", "refs/tags/v2") != v2) == ("-a" in tag)  # an annotated tag is not its commit
    state = {**state, "git_commit": git("rev-parse", "HEAD")}
    assert list(runner.resolved_record(baseline, ["5"], state, "p", "a")) == list(before)  # no v2_commit
    record = runner.resolved_record(_final_spec(), ["5"], state, "p", "a")
    assert record["v2_commit"] == v2 and list(record) == list(before) + ["v2_commit"]
    resolved = repo / "configs" / "final.resolved.yaml"
    resolved.write_text(yaml.safe_dump(record, sort_keys=False))
    runner.check_resume_code(resolved)  # `v2` where it was at the first start
    _commit(git, repo, "memo/memo_final.md", "# the memo\n")  # not a run file
    runner.check_resume_code(resolved)
    git(*tag, "-f", "v2")  # moved to the memo commit, where no run file differs
    assert not git("diff", "--name-only", v2, "v2", "--", *runner.RUN_FILES)
    moved = ("^Refusing to resume: `v2` does not point to the commit it pointed to when this final run first started "
             r"\(v2_commit in its record\)\. The scores are refused if `v2` moved \(DEVIATIONS\.md, 2026-12-18\)\.$")
    with pytest.raises(SystemExit, match=moved):
        runner.check_resume_code(resolved)
    git(*tag, "-f", "v2", v2)  # back where it was
    runner.check_resume_code(resolved)
    resolved.write_text(yaml.safe_dump({k: v for k, v in record.items() if k != "v2_commit"}, sort_keys=False))
    with pytest.raises(SystemExit, match=moved):
        runner.check_resume_code(resolved)
    git(*tag, "-f", "v2")
    base = repo / "configs" / "v1-baseline.resolved.yaml"
    base.write_text(yaml.safe_dump({**before, "git_commit": git("rev-parse", "HEAD")}, sort_keys=False))
    runner.check_resume_code(base)


def test_an_old_deviation_row_edited_after_v1_is_refused(tmp_path, monkeypatch):
    """Rows are only ever added. An edited old row would otherwise read as a new one (DEVIATIONS.md, 2026-12-04)."""
    git = _repo(tmp_path, monkeypatch)
    repo = runner.REPO_ROOT
    _commit(git, repo, "DEVIATIONS.md", deviations(approved_row("An old change")))
    git("tag", "v1")
    _v2_files(git, repo)
    _commit(git, repo, "src/gate/runner.py", "# changed\n")
    _commit(git, repo, "DEVIATIONS.md", deviations(approved_row("An old change, and `src/gate/runner.py`")))
    git("tag", "v2")
    with pytest.raises(SystemExit, match="as at `v1` were changed or removed"):
        runner.check_sealed_stage(_final_spec(), ledger_path=tmp_path / "none.csv", manifest=_manifest())


def test_the_final_run_needs_50_complete_labels_and_kappa_from_the_frozen_checker(tmp_path, monkeypatch):
    git = _repo(tmp_path, monkeypatch)
    repo = runner.REPO_ROOT
    git("tag", "v1")
    _v2_files(git, repo)
    git("tag", "v2")
    runner.check_labels_and_kappa_at_v2()
    labels = (repo / "data" / "labels" / "labels.jsonl").read_text().splitlines()
    unanswered = json.loads(labels[-1]) | {"policy_violation": ""}
    for text in (labels[:-1], labels[:-1] + [json.dumps(unanswered)], labels[:-1] + [labels[0]]):
        _commit(git, repo, "data/labels/labels.jsonl", "\n".join(text) + "\n")
        git("tag", "-f", "v2")
        with pytest.raises(SystemExit, match="holds 49 complete practice labels"):
            runner.check_labels_and_kappa_at_v2()
    _commit(git, repo, "data/labels/labels.jsonl", "\n".join(labels) + "\n")
    _commit(git, repo, runner.CHECKER_FILE, "# the checker, changed after kappa\n")
    git("tag", "-f", "v2")
    with pytest.raises(SystemExit, match="checker_sha256"):
        runner.check_labels_and_kappa_at_v2()
