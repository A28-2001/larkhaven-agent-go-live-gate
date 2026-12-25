"""The simulator audit on practice conversations (PREREG.md section 8; SPEC.md section 8.6).

At least 20 practice conversations are read and tagged for simulator-caused failures, with the rules in
docs/simulator_tagging.md. If more than 2 of the first 20 count as tagged, the other 10 v1 practice conversations
(positions 21 to 30) are read too (DEVIATIONS.md, 2026-12-13). The share goes in the memo. It is done in
phase 4, before the rules freeze at `v2`, as a dry run of them (phase 3 critique, M6), on the v1 practice
run: no other practice conversation is free to read yet.

A tagged conversation also notes the agent's first mistake, and the audit does not use the outcome, so it counts
every conversation the way a failed one is counted: with "none", any tag counts, and with a message number, only a
tag at a customer message before it (DEVIATIONS.md, 2026-12-24).

    uv run python -m gate.sim_audit show 3
    uv run python -m gate.sim_audit record 3 --tags tags.json --agent-mistake none     # or --none
    uv run python -m gate.sim_audit status

The order is one seeded shuffle (seed 300) of v1's 30 conversations: the first 20 are read first. A view is
named by its place only and hides the task, the score and how the conversation ended. Only Aakash's tags
are recorded here. They are reported, never part of the gate.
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
from gate.final_labels import _check_tags, check_agent_mistake, mistake_ok, signs_before_mistake
from gate.models import REPO_ROOT

RUN = "v1"
RUNS_DIR = REPO_ROOT / "data" / "runs"
AUDIT_PATH = REPO_ROOT / "data" / "labels" / "sim_audit.jsonl"
VIEW_DIR = REPO_ROOT / "data" / "labels" / "audit_view"
RULES_DOC = REPO_ROOT / "docs" / "simulator_tagging.md"
SEED = 300
# PREREG.md section 8 (DEVIATIONS.md, 2026-12-13): at least 20, and the other 10 v1 practice conversations
# (positions 21 to 30) if more than 2 of the first 20 count as tagged.
FIRST = 20
MORE_IF_OVER = 2
LABELER = "Aakash"


def rules_version() -> str:
    """A fingerprint of the tag rules the tags were given under."""
    return hashlib.sha256(RULES_DOC.read_bytes()).hexdigest()[:12]


def queue(run_dir: Optional[Path] = None) -> list[tuple[str, int]]:
    """(task, trial) of every v1 conversation, in one seeded shuffle. The first 20 are the audit."""
    run_dir = run_dir or RUNS_DIR / RUN
    items = []
    for f in sorted((run_dir / "tasks").glob("*.json.gz"), key=lambda p: int(p.name.split(".")[0])):
        d = json.loads(gzip.open(f).read())
        items += [(str(d["task"]["id"]), int(s.get("trial") or 0)) for s in d["simulations"]]
    random.Random(SEED).shuffle(items)
    return items


def _load(task_id: str, trial: int, run_dir: Optional[Path] = None) -> tuple[dict[str, Any], dict[str, Any]]:
    d = json.loads(gzip.open((run_dir or RUNS_DIR / RUN) / "tasks" / f"{task_id}.json.gz").read())
    return d["task"], next(s for s in d["simulations"] if int(s.get("trial") or 0) == trial)


def view_text(position: int, task_id: str, trial: int, run_dir: Optional[Path] = None) -> str:
    task, sim = _load(task_id, trial, run_dir)
    return "\n".join([
        f"# Conversation {position}",
        "",
        "Read the tagging rules in `docs/simulator_tagging.md`. Then give this conversation's simulator tags, "
        "or say it shows no sign.",
        "",
        transcript.render(task, sim, numbered=True),
    ])


def _item(position: int, items: list[tuple[str, int]]) -> tuple[str, int]:
    if not 1 <= position <= len(items):
        raise SystemExit(f"Pick a conversation from 1 to {len(items)}.")
    return items[position - 1]


def show(position: int, items: Optional[list[tuple[str, int]]] = None) -> Path:
    items = items or queue()
    task_id, trial = _item(position, items)
    VIEW_DIR.mkdir(parents=True, exist_ok=True)
    path = VIEW_DIR / f"{position:02d}.md"
    path.write_text(view_text(position, task_id, trial))
    return path


def entries(path: Optional[Path] = None) -> dict[tuple[str, int], dict[str, Any]]:
    """The latest entry of each conversation (a replacement is a newer line)."""
    path = path or AUDIT_PATH
    out: dict[tuple[str, int], dict[str, Any]] = {}
    if path.is_file():
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                out[(str(r["task_id"]), int(r.get("trial") or 0))] = r
    return out


def record(position: int, tags: list[dict[str, Any]], none: bool, replace: bool = False,
           items: Optional[list[tuple[str, int]]] = None, path: Optional[Path] = None,
           run_dir: Optional[Path] = None, agent_mistake: Any = None) -> dict[str, Any]:
    """Aakash's tags on one conversation, or that it shows no sign. Each tag names a sign, a customer message,
    a quote of it and the instruction it breaks (docs/simulator_tagging.md). With tags, `agent_mistake` is the
    agent's first mistake as typed, as gate.final_labels.record takes it (DEVIATIONS.md, 2026-12-24)."""
    path = path or AUDIT_PATH
    items = items or queue(run_dir)
    task_id, trial = _item(position, items)
    if none == bool(tags):
        raise SystemExit("Give tags, or say the conversation shows no sign: one of the two.")
    if (task_id, trial) in entries(path) and not replace:
        raise SystemExit(f"Conversation {position} is already recorded. Pass --replace to change it.")
    task, sim = _load(task_id, trial, run_dir)
    checked = _check_tags(tags, task, sim)
    row = {"position": position, "run_id": RUN, "task_id": task_id, "trial": trial, "labeler": LABELER,
           "tags": checked, "agent_mistake": check_agent_mistake(checked, agent_mistake, sim),
           "rules_version": rules_version(),
           "view_sha256": hashlib.sha256(view_text(position, task_id, trial, run_dir).encode()).hexdigest()[:12],
           "utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
           **({"replaces_earlier": True} if replace else {})}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(row) + "\n")
    return row


def share(items: Optional[list[tuple[str, int]]] = None, path: Optional[Path] = None,
          run_dir: Optional[Path] = None) -> dict[str, Any]:
    """How many of the read conversations count as tagged, and whether the other 10 v1 practice conversations
    (positions 21 to 30) must be read too. Once they must, "of" is all 30, and the share counts them. A
    conversation counts as a failed one does, whatever its outcome (DEVIATIONS.md, 2026-12-24): with the note
    "none", any tag, and with a message number, a tag at a customer message before it. Refuses, with a count, if a
    tagged conversation has no valid note: a missing one is never "none"."""
    items = items or queue(run_dir)
    done = entries(path)
    tagged_ones = [k for k in items if k in done and done[k]["tags"]]
    bad = sum(not mistake_ok(done[k].get("agent_mistake"), _load(*k, run_dir)[1]) for k in tagged_ones)
    if bad:
        raise SystemExit(f"Refusing: {bad} tagged audit entr{'y has' if bad == 1 else 'ies have'} no valid note of the "
                         f"agent's first mistake (DEVIATIONS.md, 2026-12-24). Record {'it' if bad == 1 else 'them'} "
                         "again with --replace and --agent-mistake.")
    counts = {k for k in tagged_ones if signs_before_mistake(done[k]["tags"], done[k]["agent_mistake"])}
    first = [k for k in items[:FIRST] if k in done]
    read_more = len(first) == FIRST and sum(1 for k in first if k in counts) > MORE_IF_OVER
    of = len(items) if read_more else FIRST
    read = [k for k in items[:of] if k in done]
    tagged = [k for k in read if k in counts]
    return {"read": len(read), "of": of, "tagged": len(tagged),
            "share": len(tagged) / len(read) if read else None, "read_more": read_more}


def status(items: Optional[list[tuple[str, int]]] = None, path: Optional[Path] = None,
           run_dir: Optional[Path] = None) -> str:
    items = items or queue(run_dir)
    s = share(items, path, run_dir)
    done = entries(path)
    todo = [i + 1 for i, k in enumerate(items[: s["of"]]) if k not in done]
    line = f"{s['read']} of {s['of']} read." + (f" Next: {todo[0]}." if todo else f" {s['tagged']} tagged.")
    if s["read_more"]:
        line += (f" More than {MORE_IF_OVER} of the first {FIRST} count as tagged, so the other {len(items) - FIRST} "
                 f"v1 practice conversations (positions {FIRST + 1} to {len(items)}) are read too (PREREG.md "
                 "section 8; DEVIATIONS.md, 2026-12-13).")
    return line


def main(argv: Optional[list[str]] = None) -> int:
    sealed_guard.install()
    p = argparse.ArgumentParser(description="The simulator audit on v1 practice conversations (PREREG.md section 8).")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("show")
    s.add_argument("position", type=int)
    r = sub.add_parser("record")
    r.add_argument("position", type=int)
    r.add_argument("--tags", type=Path, help="a JSON file with a list of tags (sign, message, quote, instruction)")
    r.add_argument("--none", action="store_true", help="the conversation shows no sign")
    r.add_argument("--agent-mistake", help='with --tags: the number of the agent message or tool call with the '
                                           'agent\'s first mistake, or "none" (DEVIATIONS.md, 2026-12-24)')
    r.add_argument("--replace", action="store_true")
    sub.add_parser("status")
    args = p.parse_args(argv)
    if args.cmd == "show":
        print(f"Wrote {show(args.position).relative_to(REPO_ROOT)} (conversation {args.position}).")
    elif args.cmd == "record":
        tags = json.loads(args.tags.read_text()) if args.tags else []
        record(args.position, tags, args.none, replace=args.replace, agent_mistake=args.agent_mistake)
        print(f"Recorded conversation {args.position}. " + status())
    else:
        print(status())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
