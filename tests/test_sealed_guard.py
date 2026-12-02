"""No analysis code may open a sealed run's private files (PREREG.md section 3, blinding)."""

import os

import pytest

from gate import sealed_guard
from gate.runner import SEALED_PUBLIC


def _sealed_folder(base, name="sealed-run"):
    d = base / name
    (d / "tasks").mkdir(parents=True)
    (d / ".gitignore").write_text("*\n")
    for f in ("conversations.csv", "attempts.jsonl", "results.json", "score.json", "tasks.sha256"):
        (d / f).write_text("x\n")
    (d / "tasks" / "5.json.gz").write_bytes(b"x")
    return d


def test_the_guard_is_on_for_every_test():
    assert sealed_guard._installed


def test_a_sealed_folders_private_files_cannot_be_opened(tmp_path):
    runs = tmp_path / "runs"
    d = _sealed_folder(runs)
    sealed_guard.install(runs_dir=runs)
    for private in ("conversations.csv", "attempts.jsonl", "results.json", os.path.join("tasks", "5.json.gz")):
        with pytest.raises(PermissionError, match="sealed"):
            open(d / private, "rb")
    with pytest.raises(PermissionError):
        (d / "conversations.csv").write_text("changed")  # writing is refused too


def test_the_files_the_seal_publishes_can_be_opened(tmp_path):
    runs = tmp_path / "runs"
    d = _sealed_folder(runs)
    sealed_guard.install(runs_dir=runs)
    assert "score.json" in SEALED_PUBLIC and "tasks.sha256" in SEALED_PUBLIC
    assert (d / "score.json").read_text() == "x\n"
    assert (d / "tasks.sha256").read_text() == "x\n"


def test_a_folder_without_the_seal_is_not_guarded(tmp_path):
    runs = tmp_path / "runs"
    open_run = runs / "practice"
    open_run.mkdir(parents=True)
    (open_run / "conversations.csv").write_text("x\n")
    _sealed_folder(runs)
    sealed_guard.install(runs_dir=runs)
    assert (open_run / "conversations.csv").read_text() == "x\n"


def test_the_backup_folder_is_refused_whole(tmp_path, monkeypatch):
    backup = tmp_path / "backup"
    backup.mkdir()
    (backup / "score.json").write_text("x\n")
    monkeypatch.setenv(sealed_guard.BACKUP_ENV, str(backup))
    sealed_guard.install(runs_dir=tmp_path / "no-runs")
    with pytest.raises(PermissionError):
        open(backup / "score.json")


def test_the_real_sealed_baseline_is_guarded():
    # Checked by name only: this test never tries to open a sealed file of the real repo.
    names = [d.name for d in sealed_guard.sealed_run_dirs()]
    assert "v1-baseline" in names
    guarded = {os.path.basename(root) for root, _ in sealed_guard._roots}
    assert "v1-baseline" in guarded


def test_a_console_log_next_to_a_sealed_folder_is_refused(tmp_path):
    runs = tmp_path / "runs"
    _sealed_folder(runs)
    (runs / "sealed-run-console.log").write_text("x\n")
    (runs / "practice-console.log").write_text("x\n")
    sealed_guard.install(runs_dir=runs)
    with pytest.raises(PermissionError, match="sealed"):
        open(runs / "sealed-run-console.log")
    assert (runs / "practice-console.log").read_text() == "x\n"
