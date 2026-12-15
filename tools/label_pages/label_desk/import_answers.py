"""Record answers from the practice Label Desk with `gate.labels`, after checking every one.

    uv run python tools/label_pages/label_desk/import_answers.py PULL --check
    uv run python tools/label_pages/label_desk/import_answers.py PULL --backup BACKUP_FILE

PULL is the page's saved documents (collection `labels`), pulled by the page's owner (page_docs.py says how
they may come). A document is {pos, view, rubric, why, task_resolved, false_success_claim, policy_violation,
saved}; the practice "sample" document is left out.

Each document is checked first: its place in the queue, its three answers, the rubric it was given under, and
the view it was given on (the fingerprint of the view `gate.labels show` writes). If any check fails, nothing
is recorded. A document recorded already with the same answers, reasons and view is skipped. --check records
nothing. Before recording, the labels file is copied to BACKUP_FILE. Prints counts and places only: never an
answer, a reason, a run or a task.

This is the import the 50 practice labels went through (phases 3 and 4), as one script. They are locked now.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
from pathlib import Path
from typing import Any, Optional

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[2] / "src")]

from page_docs import read_docs  # noqa: E402
from gate import labels, sealed_guard, transcript  # noqa: E402

Items = list[tuple[str, str, int]]


def reasons(doc: dict[str, Any]) -> dict[str, str]:
    why = doc.get("why") if isinstance(doc.get("why"), dict) else {}
    return {q: str(why.get(q) or "") for q in labels.QUESTIONS}


def plan(docs: list[dict[str, Any]], items: Items, path: Path) -> tuple[list[dict[str, Any]], list[int], list]:
    """(documents to record, places recorded already the same way, (place, problem) pairs)."""
    rubric, done = transcript.rubric_version(), labels.labels(path)
    todo, same, problems = [], [], []
    for doc in docs:
        n = doc["pos"]
        if not 1 <= n <= len(items):
            problems.append((n, "no such place in the queue"))
            continue
        run, task_id, trial = items[n - 1]
        why = []
        if doc.get("rubric") != rubric:
            why.append("rubric differs")
        if any(doc.get(q) not in ("yes", "no") for q in labels.QUESTIONS):
            why.append("an answer is missing")
        if doc.get("view") != hashlib.sha256(labels.view_text(n, run, task_id, trial).encode()).hexdigest()[:12]:
            why.append("view differs")
        old = done.get((run, task_id, trial))
        if old is not None and not why:
            if all(old[q] == doc[q] for q in labels.QUESTIONS) and old["reasons"] == reasons(doc) \
                    and old["view_sha256"] == doc["view"]:
                same.append(n)
                continue
            why.append("recorded already with other answers")
        if why:
            problems.append((n, ", ".join(why)))
        else:
            todo.append(doc)
    return todo, same, problems


def import_answers(docs: list[dict[str, Any]], items: Optional[Items] = None, path: Optional[Path] = None,
                   backup: Optional[Path] = None, check_only: bool = False) -> dict[str, int]:
    items = items or labels.queue()
    path = path or labels.LABELS_PATH
    todo, same, problems = plan(docs, items, path)
    for n, why in problems:
        print(f"{n} PROBLEM: {why}")
    if problems:
        raise SystemExit(f"Nothing recorded: {len(problems)} of {len(docs)} documents have problems.")
    if todo and not check_only:
        if backup is None or backup.exists():
            raise SystemExit("Nothing recorded: give --backup, a new file for a copy of the labels file.")
        if path.exists():
            shutil.copy2(path, backup)
        for doc in todo:
            labels.record(doc["pos"], {q: doc[q] for q in labels.QUESTIONS}, reasons(doc), items=items, path=path)
        done = labels.labels(path)
        wrong = [d["pos"] for d in todo if done[items[d["pos"] - 1]]["view_sha256"] != d["view"]
                 or any(done[items[d["pos"] - 1]][q] != d[q] for q in labels.QUESTIONS)]
        if wrong:
            raise SystemExit(f"Recorded, but places {wrong} do not read back as given: restore the backup.")
    return {"to_record": len(todo), "same": len(same), "recorded": 0 if check_only else len(todo)}


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Check and record answers from the practice Label Desk.")
    p.add_argument("pull", type=Path, help="the pulled page documents: a folder of pNN.json, or one JSON file")
    p.add_argument("--check", action="store_true", help="check only, record nothing")
    p.add_argument("--backup", type=Path, help="a new file for a copy of the labels file before recording")
    args = p.parse_args(argv)
    sealed_guard.install()
    items = labels.queue()
    if len(items) != labels.PRACTICE_LABELS:
        raise SystemExit(f"Nothing recorded: the queue has {len(items)} places, not {labels.PRACTICE_LABELS}.")
    docs = read_docs(args.pull, "p", skip=("sample",))
    out = import_answers(docs, items, backup=args.backup, check_only=args.check)
    print(f"Documents: {len(docs)}. To record: {out['to_record']}. Recorded already: {out['same']}. "
          f"Recorded now: {out['recorded']}. Rubric {transcript.rubric_version()}.")
    print(labels.status(items))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
