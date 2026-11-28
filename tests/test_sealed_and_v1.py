"""Sealed baseline conversations stay out of git with fingerprints committed; the v1 draw is fixed."""

import gzip
import json
import subprocess
from pathlib import Path

from gate import ledger
from gate.coverage import edit_tasks, load, pick_v1
from gate.runner import load_spec

FIXTURES = Path(__file__).parent / "fixtures"


def test_outputs_carry_a_fingerprint_for_every_task_file(tmp_path):
    ledger.write_run_outputs("fixture", FIXTURES / "results_min.json", tmp_path)
    lines = [l for l in (tmp_path / "tasks.sha256").read_text().splitlines() if not l.startswith("#")]
    assert [l.split()[1] for l in lines] == ["tasks/0.json.gz", "tasks/1.json.gz", "conversations.csv"]
    assert ledger.verify_fingerprints(tmp_path) == []


def test_fingerprints_do_not_change_when_outputs_are_rewritten(tmp_path):
    # A resume rewrites the gzip files (new timestamps). The fingerprints cover the content only.
    ledger.write_run_outputs("fixture", FIXTURES / "results_min.json", tmp_path)
    first = (tmp_path / "tasks.sha256").read_text()
    ledger.write_run_outputs("fixture", FIXTURES / "results_min.json", tmp_path)
    assert (tmp_path / "tasks.sha256").read_text() == first


def test_a_changed_or_missing_file_is_caught(tmp_path):
    ledger.write_run_outputs("fixture", FIXTURES / "results_min.json", tmp_path)
    with gzip.open(tmp_path / "tasks" / "0.json.gz", "wt") as f:
        f.write('{"swapped": true}')
    (tmp_path / "tasks" / "1.json.gz").unlink()
    assert ledger.verify_fingerprints(tmp_path) == ["tasks/0.json.gz", "tasks/1.json.gz"]
    assert ledger.main(["verify", str(tmp_path)]) == 1


def test_a_sealed_baseline_publishes_only_its_overall_score(tmp_path):
    rows = ledger.write_run_outputs("fixture", FIXTURES / "results_min.json", tmp_path)
    assert not (tmp_path / "score.json").exists()  # only the runner writes it, once a baseline is done
    ledger.write_score("fixture", rows, tmp_path, expected=2)
    score = json.loads((tmp_path / "score.json").read_text())
    # The fixture has one finished conversation and one that never finished: it counts as a failure.
    assert score["conversations"] == 2 and score["never_finished_counted_as_failures"] == 1
    assert score["success_rate"] == score["successes"] / 2
    assert set(score) == {"run_id", "conversations", "successes", "success_rate",
                          "never_finished_counted_as_failures"}
    # Per-task scores stay sealed, but their fingerprint is published, so they cannot change later.
    (tmp_path / "conversations.csv").write_text("run_id,task_id,reward\nfixture,0,1.0\n")
    assert ledger.verify_fingerprints(tmp_path) == ["conversations.csv"]


def test_the_v1_config_is_the_seeded_draw():
    drawn = pick_v1()
    assert pick_v1() == drawn
    assert load_spec(Path("configs/v1.yaml")).task_ids == drawn
    _, side = load()
    assert len(set(drawn)) == 30 and all(side[i] == "train" for i in drawn)
    for edit_id, lists in edit_tasks().items():
        assert sum(1 for i in drawn if i in lists["train"]) >= 2, edit_id


def test_verify_against_a_commit_catches_a_rewritten_manifest(tmp_path):
    # Rerunning the runner rewrites the local tasks.sha256, so only the committed copy is proof.
    def git(*args):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
                       cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    run_dir = tmp_path / "run"
    ledger.write_run_outputs("fixture", FIXTURES / "results_min.json", run_dir)
    git("add", "run/tasks.sha256")
    git("commit", "-q", "-m", "scores and fingerprints")
    assert ledger.verify_fingerprints(run_dir, "HEAD") == []
    # Swap a conversation and rewrite the local manifest to match, as a rerun would.
    with gzip.open(run_dir / "tasks" / "0.json.gz", "wt") as f:
        f.write('{"swapped": true}')
    import hashlib
    swapped = hashlib.sha256(b'{"swapped": true}').hexdigest()
    manifest = run_dir / "tasks.sha256"
    lines = manifest.read_text().splitlines()
    manifest.write_text("\n".join(f"{swapped}  tasks/0.json.gz" if l.endswith("tasks/0.json.gz") else l
                                  for l in lines) + "\n")
    assert ledger.verify_fingerprints(run_dir) == []
    assert ledger.verify_fingerprints(run_dir, "HEAD") == ["tasks/0.json.gz"]


def test_failed_attempts_are_logged_once_and_fingerprinted(tmp_path):
    results = tmp_path / "results.json"
    sims = [{"id": "a", "task_id": "100", "trial": 0, "termination_reason": "infrastructure_error",
             "info": {"error_type": "RateLimitError", "error": "quota"}},
            {"id": "b", "task_id": "12", "trial": 0, "termination_reason": "user_stop",
             "reward_info": {"reward": 1.0}}]
    results.write_text(json.dumps({"simulations": sims}))
    assert ledger.append_infra_log(results, tmp_path) == 1
    assert ledger.append_infra_log(results, tmp_path) == 0  # the same attempt is logged once
    rows = ledger.write_run_outputs("r", results, tmp_path)
    assert [r["task_id"] for r in rows] == ["12", "100"]  # numeric order, as the interval uses
    assert "infra_log.jsonl" in (tmp_path / "tasks.sha256").read_text()
    assert ledger.verify_fingerprints(tmp_path) == []
