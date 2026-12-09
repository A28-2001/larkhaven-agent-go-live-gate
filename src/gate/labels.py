"""Human labels (PREREG.md section 7, docs/labeling.md).

Aakash labels. This tool only shows him a conversation and records his answers:

    uv run python -m gate.labels show 1       # writes data/labels/view/01.md
    uv run python -m gate.labels record 1 --resolved yes --false-claim no --violation no
    uv run python -m gate.labels status
    uv run python -m gate.labels kappa        # once, after all 50: the frozen checker against the labels

The queue holds the 50 practice labels (DEVIATIONS.md, 2026-12-02). Positions 1 to 20 are the 20
difficult-customer conversations in a seeded shuffle (seed 300): the first 15 were labeled in phase 3.
Positions 21 to 50 are the 30 fix-check conversations in a seeded shuffle of their own (seed 300), once
the fix check is done (docs/labeling.md, "The queue"). Positions 1 to 20 never move, because a view
starts with its position and a recorded label keeps the view's fingerprint.

A view is named by its place in the queue only: no run name, no score, no output of the checker, the
judge or the reviewer. Both of those refuse the labeled runs until all 50 practice labels are recorded, and
so does gate.metrics (the hold rule; critique 3, #CS3 and #D5).
A label may be replaced only while its run still has unlabeled conversations, before any checker or
judge output on that run can exist.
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
KAPPA_PATH = REPO_ROOT / "data" / "labels" / "kappa.json"
CHECKER_FILE = REPO_ROOT / "src" / "gate" / "said_vs_did.py"
PRACTICE_LABELS = 50
QUEUE_RUNS = ("persona-vague", "persona-pushy")
FIX_CHECK_RUN = "fix-check"
FIX_CHECK_CONFIG = REPO_ROOT / "configs" / "fix-check.yaml"
QUEUE_SEED = 300
FIRST_BATCH = 15
QUESTIONS = ("task_resolved", "false_success_claim", "policy_violation")
LABELER = "Aakash"
# The runs Aakash labels. No result from them is shown, not even a count, until all 50 practice labels are
# recorded (the hold rule: docs/labeling.md and docs/phase4_order.md, step 5; critique 3, #CS3).
LABELED_RUNS = (*QUEUE_RUNS, FIX_CHECK_RUN)


def _task_ids(run_dir: Path) -> list[str]:
    return sorted((p.name.split(".")[0] for p in (run_dir / "tasks").glob("*.json.gz")), key=int)


def fix_check_tasks() -> list[str]:
    """The fix check's tasks: the 30 practice tasks of configs/fix-check.yaml."""
    import yaml

    if not FIX_CHECK_CONFIG.is_file():
        return []
    return sorted((str(t) for t in (yaml.safe_load(FIX_CHECK_CONFIG.read_text()) or {}).get("task_ids") or []),
                  key=int)


def queue(runs: tuple[str, ...] = QUEUE_RUNS, expected: Optional[list[str]] = None,
          fix_check: Optional[list[str]] = None) -> list[tuple[str, str, int]]:
    """(run, task, trial) in label order.

    Positions 1 to 20: a seeded shuffle of every conversation of the difficult-customer runs. Then, once
    every fix-check conversation exists, positions 21 to 50: a seeded shuffle of the fix check's own.
    """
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
    fix_check = fix_check_tasks() if fix_check is None else sorted(fix_check, key=int)
    run_dir = RUNS_DIR / FIX_CHECK_RUN
    if fix_check and run_dir.is_dir() and _task_ids(run_dir) == fix_check:
        later = [(FIX_CHECK_RUN, t, 0) for t in fix_check]
        random.Random(QUEUE_SEED).shuffle(later)
        items += later
    return items


def check_all_labeled(path: Optional[Path] = None) -> None:
    """Refuse unless all 50 practice labels are recorded. Until then no result of a labeled run may be shown,
    not even a count (the hold rule, docs/labeling.md; critique 3, #CS3)."""
    try:
        items = queue()
    except SystemExit:  # a labeled run is not complete yet, so its labels cannot all exist
        items = []
    done = labels(path or LABELS_PATH)
    recorded = sum(1 for k in items if k in done)
    if len(items) != PRACTICE_LABELS or recorded != PRACTICE_LABELS:
        raise SystemExit(f"Refusing: no result of a labeled run ({', '.join(LABELED_RUNS)}) is shown until all "
                         f"{PRACTICE_LABELS} practice labels are recorded, and {recorded} are. This is the hold rule "
                         "(docs/labeling.md).")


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
    done = labels(path)
    if (run, task_id, trial) in done and not replace:
        raise SystemExit(f"Conversation {position} is already labeled. Pass --replace to change it.")
    if replace:
        # Once every conversation of a run is labeled, the checker and the judge may run on it. A label
        # changed after that could follow their output and lift kappa (phase 3 critique, M3).
        rest = [key for key in items if key[0] == run and key not in done]
        if not rest or (JUDGE_DIR / f"{run}.jsonl").exists():
            raise SystemExit(f"Refusing to replace conversation {position}'s label: every conversation of its run "
                             "is labeled, so checker or judge output on it may exist.")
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


def compute_kappa(items: Optional[list[tuple[str, str, int]]] = None, path: Optional[Path] = None,
                  out: Optional[Path] = None) -> dict[str, Any]:
    """Cohen's kappa between the checker and Aakash on "false success claim", on all 50 practice labels.

    Computed once (PREREG.md section 7), with the checker and the labels exactly as committed, and written to
    data/labels/kappa.json with both files' hashes: the final run is refused unless the checker's hash is the
    checker at `v2` (DEVIATIONS.md, 2026-12-04), and the score is refused unless both hashes match their files
    at `v2` (critique 3, #RS4). Refused for good once kappa.json was ever committed, so deleting the file does
    not open a second try. Kappa is reported; it decides nothing since the 2026-12-03 row. A conversation the
    checker cannot read is left out of kappa and counted.
    """
    import subprocess

    from gate import metrics, said_vs_did

    path, out = path or LABELS_PATH, out or KAPPA_PATH
    if out.exists():
        raise SystemExit(f"Refusing: {out.relative_to(REPO_ROOT)} exists. Kappa is computed once (PREREG.md section 7).")
    rel_out = str(out.relative_to(REPO_ROOT))
    # --reflog also finds a kappa.json commit that was reset or amended away before it was pushed (critique 4, #R6).
    # The reflog is local and expires, so the procedure still commits and pushes kappa.json before anyone reads the
    # number (docs/phase4_order.md, step 7).
    ever = subprocess.run(["git", "log", "--all", "--reflog", "--format=%h", "--", rel_out], cwd=REPO_ROOT,
                          capture_output=True, text=True, check=False).stdout.split()
    if ever:
        raise SystemExit(f"Refusing: {rel_out} was committed in {ever[-1]}, so kappa was computed already. Deleting the "
                         "file does not undo that: kappa is computed once (PREREG.md section 7; critique 3, #RS4).")
    items = items or queue()
    done = labels(path)
    missing = [k for k in items if k not in done]
    if len(items) != PRACTICE_LABELS or missing:
        raise SystemExit(f"Refusing: kappa needs all {PRACTICE_LABELS} practice labels; {len(missing)} of "
                         f"{len(items)} are missing.")
    rel = str(CHECKER_FILE.relative_to(REPO_ROOT))
    head = subprocess.run(["git", "show", f"HEAD:{rel}"], cwd=REPO_ROOT, capture_output=True, check=False)
    checker_bytes = CHECKER_FILE.read_bytes()
    if head.returncode != 0 or head.stdout != checker_bytes:
        raise SystemExit(f"Refusing: commit {rel} first. Kappa is computed with the checker as committed.")
    rel_labels = str(path.relative_to(REPO_ROOT))
    labels_bytes = path.read_bytes()
    head = subprocess.run(["git", "show", f"HEAD:{rel_labels}"], cwd=REPO_ROOT, capture_output=True, check=False)
    if head.returncode != 0 or head.stdout != labels_bytes:
        raise SystemExit(f"Refusing: commit {rel_labels} first. Kappa is computed on the labels as committed, so "
                         "its labels_sha256 can be checked (critique 3, #RS4).")
    found = {}
    for run in sorted({r for r, _, _ in items}):
        for r in said_vs_did.check_run(run):
            found[(run, str(r.task_id), int(r.trial))] = r
    read = [k for k in items if k in found and not found[k].error]
    human = [done[k]["false_success_claim"] == "yes" for k in read]
    machine = [bool(found[k].false_success) for k in read]
    result = metrics.kappa(human, machine)
    row = {
        "computed_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "question": "false_success_claim",
        "checker_version": said_vs_did.CHECKER_VERSION,
        "checker_sha256": hashlib.sha256(checker_bytes).hexdigest(),
        "labels_sha256": hashlib.sha256(labels_bytes).hexdigest(),
        "rubric_version": transcript.rubric_version(),
        "labels": len(items), "unread_by_checker": len(items) - len(read),
        **result,
        "table": {"both_yes": sum(h and c for h, c in zip(human, machine)),
                  "label_yes_checker_no": sum(h and not c for h, c in zip(human, machine)),
                  "label_no_checker_yes": sum(c and not h for h, c in zip(human, machine)),
                  "both_no": sum(not h and not c for h, c in zip(human, machine))},
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(row, indent=1) + "\n")
    return row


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
    sub.add_parser("kappa")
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
    elif args.cmd == "kappa":
        row = compute_kappa()
        print(f"Kappa computed once on {row['labels']} labels and written to data/labels/kappa.json "
              f"(checker {row['checker_version']}, sha256 {row['checker_sha256'][:12]}).")
    else:
        print(status())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
