"""Shared test setup."""

import pytest

from gate import policy_patch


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
