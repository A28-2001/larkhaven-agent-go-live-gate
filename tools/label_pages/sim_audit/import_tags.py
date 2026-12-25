"""Record tags from the simulator audit page with `gate.sim_audit`, after checking every one.

    uv run python tools/label_pages/sim_audit/import_tags.py PULL --check
    uv run python tools/label_pages/sim_audit/import_tags.py PULL --backup BACKUP_FILE

PULL is the page's saved documents (collection `audit`), pulled by the page's owner (page_docs.py says how
they may come). A document is {pos, view, rules, none, tags: [{sign, message, quote, instruction}], agent_mistake,
saved}. agent_mistake is the agent's first mistake as typed, "" when the document has no tags (DEVIATIONS.md,
2026-12-24).

Each document is checked first: its place in the audit order, the tagging rules it was given under, the view
it was given on (the fingerprint of the view `gate.sim_audit show` writes), "no sign" or tags but not both,
every tag by the rules `gate.sim_audit record` applies, and with tags the agent's first mistake. If any check
fails, nothing is recorded. A conversation recorded already with the same tags and the same note of the agent's
first mistake is skipped; one recorded differently is a problem, since only a deliberate `gate.sim_audit record
--replace` changes it. --check records nothing. Before recording, the audit file is
copied to BACKUP_FILE. Prints counts and places only: never a tag, a quote, a run or a task.

Import after every session: the tags count only once they are recorded here.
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
from gate import sealed_guard, sim_audit  # noqa: E402
from gate.final_labels import _check_tags, check_agent_mistake  # noqa: E402

Items = list[tuple[str, int]]


def plan(docs: list[dict[str, Any]], items: Items, path: Path) -> tuple[list[dict[str, Any]], list[int], list]:
    """(documents to record, places recorded already the same way, (place, problem) pairs)."""
    rules, done = sim_audit.rules_version(), sim_audit.entries(path)
    todo, same, problems = [], [], []
    for doc in docs:
        n = doc["pos"]
        if not 1 <= n <= len(items):
            problems.append((n, "no such place in the audit order"))
            continue
        task_id, trial = items[n - 1]
        why, tags, note = [], doc.get("tags") or [], None
        if doc.get("rules") != rules:
            why.append("tagging rules differ")
        if doc.get("view") != hashlib.sha256(sim_audit.view_text(n, task_id, trial).encode()).hexdigest()[:12]:
            why.append("view differs")
        if (doc.get("none") is True) == bool(tags) or not isinstance(tags, list):
            why.append("give tags or no sign, one of the two")
            checked = None
        else:
            task, sim = sim_audit._load(task_id, trial)
            try:
                checked = _check_tags(tags, task, sim)
            except (SystemExit, AttributeError):  # its message names a message number: places only here.
                checked = None  # AttributeError: a tag that is not an object
                why.append("a tag does not meet the tag rules (sign, message, quote, instruction)")
            else:
                try:
                    note = check_agent_mistake(checked, doc.get("agent_mistake"), sim)
                except SystemExit:  # likewise
                    why.append("the first mistake is missing, noted without tags, or not an agent message, tool "
                               "call or none")
        old = done.get((task_id, trial))
        if old is not None and not why:
            if (old["tags"] == checked and old.get("agent_mistake") == note and old["view_sha256"] == doc["view"]
                    and old["rules_version"] == rules):
                same.append(n)
                continue
            why.append("recorded already with other tags or another first mistake")
        if why:
            problems.append((n, ", ".join(why)))
        else:
            todo.append(doc)
    return todo, same, problems


def import_tags(docs: list[dict[str, Any]], items: Optional[Items] = None, path: Optional[Path] = None,
                backup: Optional[Path] = None, check_only: bool = False) -> dict[str, int]:
    items = items or sim_audit.queue()
    path = path or sim_audit.AUDIT_PATH
    todo, same, problems = plan(docs, items, path)
    for n, why in problems:
        print(f"{n} PROBLEM: {why}")
    if problems:
        raise SystemExit(f"Nothing recorded: {len(problems)} of {len(docs)} documents have problems.")
    if todo and not check_only:
        if backup is None or backup.exists():
            raise SystemExit("Nothing recorded: give --backup, a new file for a copy of the audit file.")
        if path.exists():
            shutil.copy2(path, backup)
        for doc in todo:
            sim_audit.record(doc["pos"], doc.get("tags") or [], doc.get("none") is True, items=items, path=path,
                             agent_mistake=doc.get("agent_mistake"))
    return {"to_record": len(todo), "same": len(same), "recorded": 0 if check_only else len(todo)}


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Check and record tags from the simulator audit page.")
    p.add_argument("pull", type=Path, help="the pulled page documents: a folder of aNN.json, or one JSON file")
    p.add_argument("--check", action="store_true", help="check only, record nothing")
    p.add_argument("--backup", type=Path, help="a new file for a copy of the audit file before recording")
    args = p.parse_args(argv)
    sealed_guard.install()
    items = sim_audit.queue()
    docs = read_docs(args.pull, "a")
    out = import_tags(docs, items, backup=args.backup, check_only=args.check)
    print(f"Documents: {len(docs)}. To record: {out['to_record']}. Recorded already: {out['same']}. "
          f"Recorded now: {out['recorded']}. Rules {sim_audit.rules_version()}.")
    print(sim_audit.status(items))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
