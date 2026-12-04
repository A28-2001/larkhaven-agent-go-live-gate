"""Test helpers: what the final run needs at `v2` (gate.runner.check_sealed_stage)."""

import hashlib
import json
from pathlib import Path

from gate import runner

HEADER = ("# Deviations\n\n| Date | What changed | From | To | Reason | Approved by |\n"
          "|---|---|---|---|---|---|\n")


def write_v2_files(repo: Path) -> None:
    """Every file REQUIRED_AT_V2, with 50 complete practice labels and kappa from this checker."""
    for rel in runner.REQUIRED_AT_V2:
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(f"# {rel}\n")
    rows = [{"run_id": run, "task_id": str(t), "trial": 0, **{q: "no" for q in runner.LABEL_QUESTIONS}}
            for run, n in (("persona-vague", 10), ("persona-pushy", 10), ("fix-check", 30)) for t in range(n)]
    (repo / "data" / "labels" / "labels.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    checker = hashlib.sha256((repo / runner.CHECKER_FILE).read_bytes()).hexdigest()
    (repo / "data" / "labels" / "kappa.json").write_text(json.dumps({"checker_sha256": checker}) + "\n")


def approved_row(what: str, approved: str = "Aakash, 2026-12-04") -> str:
    return f"| 2026-12-04 | {what} | before | after | why | {approved} |"


def deviations(*rows: str) -> str:
    return HEADER + "".join(row + "\n" for row in rows)
