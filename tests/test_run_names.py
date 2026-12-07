"""Several modules keep their own copy of the run names. They must all agree (critique 3, #CS2)."""

import yaml

from gate import final_labels, labels, metrics, review, runner, said_vs_did, sealed_guard
from gate.models import REPO_ROOT


def test_every_copy_of_the_sealed_run_names_agrees():
    assert sealed_guard.SEALED_RUNS == final_labels.SEALED_RUNS == review.SEALED_RUNS == said_vs_did.SEALED_RUNS


def test_the_sealed_runs_are_the_runs_whose_config_has_a_stage():
    staged = set()
    for p in sorted((REPO_ROOT / "configs").glob("*.yaml")):
        if not p.name.endswith(".resolved.yaml"):
            d = yaml.safe_load(p.read_text()) or {}
            if d.get("stage"):
                staged.add(d["run_id"])
    assert staged == set(sealed_guard.SEALED_RUNS)


def test_every_copy_of_the_labeled_run_names_agrees():
    assert labels.LABELED_RUNS == runner.LABELED_RUNS == said_vs_did.LABELED_RUNS


def test_every_copy_of_the_runs_folder_agrees():
    modules = (final_labels, labels, metrics, runner, said_vs_did, sealed_guard)
    assert {m.RUNS_DIR for m in modules} == {REPO_ROOT / "data" / "runs"}
