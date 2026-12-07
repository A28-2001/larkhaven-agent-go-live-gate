"""Shared test setup."""

import csv
import os

# Importing LiteLLM through the repo's .venv loads the repo's .env, keys included, unless LITELLM_MODE is
# PRODUCTION. Tests mock every model call, so no test needs a key (critique 3, hardening).
os.environ["LITELLM_MODE"] = "PRODUCTION"
# tau2 calls load_dotenv() on import (tau2/utils/utils.py:14). Its find_dotenv walks up from tau2's own folder, so
# tests run from a copy of the repo, with tau2 from the live .venv, would load the live repo's .env: keys and
# SEALED_BACKUP_DIR. python-dotenv's load_dotenv honors this switch. The sealed guard still reads the backup path
# alone with dotenv_values, which ignores the switch (main session's check, Dec 5, 2026).
os.environ["PYTHON_DOTENV_DISABLED"] = "1"

import pytest

from gate import policy_patch, sealed_guard

# PREREG.md section 3: no code opens a sealed run's private files before the final run is done.
# Every test runs with the guard on, so a test that would open one fails instead.
_REAL_SEALED = set(sealed_guard.install())


@pytest.fixture(autouse=True, scope="session")
def _no_real_sealed_file_was_touched():
    # Code that swallowed the guard's PermissionError would pass its test. The guard logs every refusal.
    import os

    yield
    real = [(os.path.basename(root), rel) for root, rel in sealed_guard.refused
            if os.path.basename(root) in _REAL_SEALED and "pytest-of-" not in root]
    assert not real, f"Code tried to open sealed files of the real repo: {real}"


@pytest.fixture(autouse=True)
def _ledger_without_sealed_runs(monkeypatch, tmp_path_factory):
    # Until Dec 4, 2026, gate.runner's plan read the conversations.csv of the latest run of the same
    # models (measured_minutes_per_conv), a sealed run's per-task file once the baseline finished. It
    # now reads data/ledger.csv only. Tests still see the ledger without the rows of sealed runs, so no
    # test depends on them. A test that needs its own ledger still sets one.
    from gate import runner

    src = runner.LEDGER_PATH
    if not src.is_file():
        return
    sealed = {d.name for d in sealed_guard.sealed_run_dirs()}
    with src.open(newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        rows = [r for r in reader if r["run_id"] not in sealed]
    dst = tmp_path_factory.mktemp("ledger") / "ledger.csv"
    with dst.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    monkeypatch.setattr(runner, "LEDGER_PATH", dst)


@pytest.fixture(autouse=True)
def _restore_tau2_policy_registry():
    # gate.runner.main installs the policy patch (also in dry runs). Undo it after every test,
    # so no test sees another test's policy.
    yield
    policy_patch.uninstall()


@pytest.fixture(autouse=True)
def _restore_tau2_retry(monkeypatch):
    # gate.runner.main wraps tau2's run_with_retry to log every attempt into its run folder.
    # monkeypatch puts the original back after every test.
    from tau2.runner import batch

    monkeypatch.setattr(batch, "run_with_retry", batch.run_with_retry)
