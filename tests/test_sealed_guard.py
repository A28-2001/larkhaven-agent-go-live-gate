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


def test_no_env_file_is_loaded_into_the_tests():
    # tau2 calls load_dotenv() on import, which would put the live repo's .env, SEALED_BACKUP_DIR included, into
    # every test's environment (tests/conftest.py). Only whether the name is set is checked: no value, and no
    # environment, is ever printed.
    import tau2.utils  # noqa: F401

    switch_on = os.environ.get("PYTHON_DOTENV_DISABLED") == "1"
    leaked = sealed_guard.BACKUP_ENV in os.environ
    assert switch_on, "tests/conftest.py must set PYTHON_DOTENV_DISABLED=1 before anything imports tau2"
    assert not leaked, "SEALED_BACKUP_DIR is set in the tests: a .env was loaded, or the shell exports it"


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


def test_a_sealed_run_is_sealed_by_name_even_without_its_marker(tmp_path):
    """Critique 3, #CS2: `git clean -fd` or `git stash -u` can delete the marker. The files stay refused, and
    the process stops until the marker is back."""
    runs = tmp_path / "runs"
    d = runs / "final"
    (d / "tasks").mkdir(parents=True)
    (d / "conversations.csv").write_text("x\n")
    (d / "tasks" / "5.json.gz").write_bytes(b"x")
    assert d in sealed_guard.sealed_run_dirs(runs)
    with pytest.raises(SystemExit, match="lost its seal marker"):
        sealed_guard.install(runs_dir=runs)
    for private in ("conversations.csv", os.path.join("tasks", "5.json.gz")):
        with pytest.raises(PermissionError, match="sealed"):
            open(d / private, "rb")
    sealed_guard.refused[:] = [r for r in sealed_guard.refused if not r[0].startswith(str(tmp_path))]


def test_a_lost_marker_stops_nothing_once_every_file_may_be_read(tmp_path, monkeypatch):
    runs = tmp_path / "runs"
    (runs / "final" / "tasks").mkdir(parents=True)
    monkeypatch.setattr(sealed_guard, "_stage", sealed_guard._stage)  # put the real step back afterwards
    monkeypatch.setattr(sealed_guard, "stage", lambda: 2)
    assert "final" in sealed_guard.install(runs_dir=runs)
