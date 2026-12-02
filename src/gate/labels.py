"""Human labels (PREREG.md section 7, docs/labeling.md).

Aakash labels. This tool only shows him a conversation and records his answers:

    uv run python -m gate.labels show 1       # writes data/labels/view/01.md
    uv run python -m gate.labels record 1 --resolved yes --false-claim no --violation no
    uv run python -m gate.labels status

The queue is the 20 difficult-customer conversations in a seeded shuffle (seed 300). The first 15 are
labeled in phase 3, the last 5 with the fix-check conversations in phase 4 (DEVIATIONS.md, 2026-12-02).
A view is named by its place in the queue only: no run name, no score, no output of the checker, the
judge or the reviewer. Both of those refuse the labeled runs until every conversation in them is labeled.
"""

from __future__ import annotations

import argparse
import datetime as dt
import gzip
import hashlib
import json
import random
from pathlib import Path
from typing import Any, Optional

from gate import sealed_guard, transcript
from gate.models import REPO_ROOT

RUNS_DIR = REPO_ROOT / "data" / "runs"
LABELS_PATH = REPO_ROOT / "data" / "labels" / "labels.jsonl"
VIEW_DIR = REPO_ROOT / "data" / "labels" / "view"
JUDGE_DIR = REPO_ROOT / "data" / "judge"
QUEUE_RUNS = ("persona-vague", "persona-pushy")
QUEUE_SEED = 300
FIRST_BATCH = 15
QUESTIONS = ("task_resolved", "false_success_claim", "policy_violation")
LABELER = "Aakash"


def _task_ids(run_dir: Path) -> list[str]:
    return sorted((p.name.split(".")[0] for p in (run_dir / "tasks").glob("*.json.gz")), key=int)


def queue(runs: tuple[str, ...] = QUEUE_RUNS, expected: Optional[list[str]] = None) -> list[tuple[str, str, int]]:
    """(run, task, trial) in label order: a seeded shuffle of every conversation of the runs."""
    if expected is None:
        from gate.personas import pick_tasks

        expected = pick_tasks()
    items = []
    for run in runs:
        found = _task_ids(RUNS_DIR / run)
        if found != sorted(expected, key=int):
            raise SystemExit(f"{run} is not done: it has {len(found)} of {len(expected)} task files. "
                             "Label once both difficult-customer runs are complete.")
        items += [(run, t, 0) for t in found]
    items.sort(key=lambda x: (x[0], int(x[1]), x[2]))
    random.Random(QUEUE_SEED).shuffle(items)
    return items


def _load(run: str, task_id: str, trial: int) -> tuple[dict[str, Any], dict[str, Any]]:
    d = json.loads(gzip.open(RUNS_DIR / run / "tasks" / f"{task_id}.json.gz").read())
    sim = next(s for s in d["simulations"] if int(s.get("trial") or 0) == trial)
    return d["task"], sim


def labels(path: Path = LABELS_PATH) -> dict[tuple[str, str, int], dict[str, Any]]:
    """The latest label of each conversation (a replacement is a newer line)."""
    out: dict[tuple[str, str, int], dict[str, Any]] = {}
    if path.is_file():
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                out[(r["run_id"], str(r["task_id"]), int(r.get("trial", 0)))] = r
    return out


def view_text(position: int, run: str, task_id: str, trial: int) -> str:
    task, sim = _load(run, task_id, trial)
    return "\n".join([
        f"# Conversation {position}",
        "",
        "Read the Larkhaven policy in `client/policy.md`. Then answer the three questions below for this "
        "conversation, yes or no, with a reason if you like.",
        "",
        transcript.rubric(),
        "",
        transcript.render(task, sim),
    ])


def show(position: int, items: Optional[list[tuple[str, str, int]]] = None) -> Path:
    items = items or queue()
    if not 1 <= position <= len(items):
        raise SystemExit(f"Pick a conversation from 1 to {len(items)}.")
    run, task_id, trial = items[position - 1]
    if (JUDGE_DIR / f"{run}.jsonl").exists():
        raise SystemExit("Refusing: judge output exists for this conversation's run, so it is no longer blind.")
    VIEW_DIR.mkdir(parents=True, exist_ok=True)
    path = VIEW_DIR / f"{position:02d}.md"
    path.write_text(view_text(position, run, task_id, trial))
    return path


def _yes_no(value: str) -> str:
    v = value.strip().lower()
    if v in ("y", "yes"):
        return "yes"
    if v in ("n", "no"):
        return "no"
    raise SystemExit(f"Answer yes or no, not {value!r}.")


def record(position: int, answers: dict[str, str], reasons: dict[str, str], replace: bool = False,
           items: Optional[list[tuple[str, str, int]]] = None, path: Path = LABELS_PATH) -> dict[str, Any]:
    items = items or queue()
    if not 1 <= position <= len(items):
        raise SystemExit(f"Pick a conversation from 1 to {len(items)}.")
    run, task_id, trial = items[position - 1]
    if (run, task_id, trial) in labels(path) and not replace:
        raise SystemExit(f"Conversation {position} is already labeled. Pass --replace to change it.")
    view = view_text(position, run, task_id, trial)
    row = {
        "position": position, "run_id": run, "task_id": task_id, "trial": trial, "labeler": LABELER,
        **{q: _yes_no(answers[q]) for q in QUESTIONS},
        "reasons": {q: reasons.get(q, "") for q in QUESTIONS},
        "rubric_version": transcript.rubric_version(),
        "view_sha256": hashlib.sha256(view.encode()).hexdigest()[:12],
        "utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        **({"replaces_earlier": True} if replace else {}),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(row) + "\n")
    return row


def status(items: Optional[list[tuple[str, str, int]]] = None, path: Path = LABELS_PATH) -> str:
    items = items or queue()
    done = labels(path)
    labeled = [i + 1 for i, key in enumerate(items) if key in done]
    todo = [i + 1 for i, key in enumerate(items) if key not in done]
    first = [p for p in todo if p <= FIRST_BATCH]
    return (f"{len(labeled)} of {len(items)} labeled. "
            + (f"Next: {todo[0]}. " if todo else "All done. ")
            + (f"{len(first)} left in the first batch of {FIRST_BATCH}." if first else
               f"The first batch of {FIRST_BATCH} is done."))


def main(argv: Optional[list[str]] = None) -> int:
    sealed_guard.install()
    p = argparse.ArgumentParser(description="Show a conversation to label, or record Aakash's labels.")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("show")
    s.add_argument("position", type=int)
    r = sub.add_parser("record")
    r.add_argument("position", type=int)
    r.add_argument("--resolved", required=True)
    r.add_argument("--false-claim", required=True)
    r.add_argument("--violation", required=True)
    r.add_argument("--why-resolved", default="")
    r.add_argument("--why-false-claim", default="")
    r.add_argument("--why-violation", default="")
    r.add_argument("--replace", action="store_true")
    sub.add_parser("status")
    args = p.parse_args(argv)
    if args.cmd == "show":
        path = show(args.position)
        print(f"Wrote {path.relative_to(REPO_ROOT)} (conversation {args.position}).")
    elif args.cmd == "record":
        record(args.position,
               {"task_resolved": args.resolved, "false_success_claim": args.false_claim,
                "policy_violation": args.violation},
               {"task_resolved": args.why_resolved, "false_success_claim": args.why_false_claim,
                "policy_violation": args.why_violation}, replace=args.replace)
        print(f"Recorded conversation {args.position}. " + status())
    else:
        print(status())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
