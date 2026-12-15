"""Data for the practice Label Desk (index.html here): the blind views `gate.labels show` writes, as JSON.

    uv run python tools/label_pages/label_desk/export.py sample OUT_DIR   # one v1 practice chat, to try the page
    uv run python tools/label_pages/label_desk/export.py queue OUT_DIR    # the 50 practice conversations, in order

Writes views.json and meta.json into OUT_DIR, a folder outside the repo. Each view carries the fingerprint of
its text, so a saved answer can be checked against the view it was given on. meta.json holds the rubric, its
fingerprint and the Larkhaven policy. Publish index.html with these two files. Nothing is written if the data
names a run, holds a persona or shows a score (blind_guard.py).

This is the export the 50 practice labels were given on (phases 3 and 4). They are locked now.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[2] / "src")]

import blind_guard  # noqa: E402
from gate import labels, sealed_guard, transcript  # noqa: E402

SAMPLE = ("v1", "88")  # a practice task that is not one of the 10 persona tasks
PREFIXES = (("Customer: ", "customer"), ("Agent calls ", "call"), ("Agent: ", "agent"),
            ("Tool result (error): ", "error"), ("Tool result: ", "result"))


def pretty(text: str) -> str:
    try:
        return json.dumps(json.loads(text), indent=1, ensure_ascii=False)
    except (json.JSONDecodeError, TypeError):
        return text


def chat_items(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for line in transcript.chat(messages):
        for prefix, kind in PREFIXES:
            if line.startswith(prefix):
                text = line[len(prefix):]
                out.append({"k": kind, "t": pretty(text) if kind in ("result", "error") else text})
                break
        else:
            raise ValueError(f"unknown chat line: {line[:40]!r}")
    return out


def record(pos: int | str, task: dict[str, Any], sim: dict[str, Any], view_text: str) -> dict[str, Any]:
    return {"pos": pos, "view": hashlib.sha256(view_text.encode()).hexdigest()[:12],
            "instructions": [i[2:] if i.startswith("- ") else i for i in transcript.instructions(task)],
            "chat": chat_items(sim["messages"]),
            "changes": transcript.database_changes(task, sim["messages"])}


def questions() -> list[dict[str, Any]]:
    """The rubric block split into its three questions; the detail bullets of a question stay with it."""
    items = re.split(r"\n(?=\d\. )", transcript.rubric())
    if len(items) != len(labels.QUESTIONS):
        raise SystemExit("Refusing: the rubric must hold three numbered questions.")
    out = []
    for key, item in zip(labels.QUESTIONS, items):
        head, *rules = item.split("\n")
        m = re.match(r"\d\. \*\*(.+?)\*\* (.*)", head)
        out.append({"key": key, "title": m.group(1).rstrip("."), "text": m.group(2),
                    "rules": [r.strip()[2:] for r in rules if r.strip()]})
    joined = "\n".join(f"{i + 1}. **{q['title']}.** {q['text']}" + "".join(f"\n   - {r}" for r in q["rules"])
                       for i, q in enumerate(out))
    if joined != transcript.rubric():
        raise SystemExit("Refusing: splitting the rubric changed its words.")
    return out


def build(mode: str, queue: list[tuple[str, str, int]] | None = None) -> tuple[list[dict[str, Any]], dict, list]:
    if mode == "sample":
        run, task_id = SAMPLE
        d = json.loads(gzip.open(labels.RUNS_DIR / run / "tasks" / f"{task_id}.json.gz").read())
        task, sim = d["task"], d["simulations"][0]
        items, runs = [record("sample", task, sim, transcript.render(task, sim))], [run]
    elif mode == "queue":
        queue = queue or labels.queue()
        items = []
        for i, (run, task_id, trial) in enumerate(queue, start=1):
            task, sim = labels._load(run, task_id, trial)
            items.append(record(i, task, sim, labels.view_text(i, run, task_id, trial)))
        runs = sorted({r for r, _, _ in queue})
    else:
        raise SystemExit("mode: sample or queue")
    meta = {"mode": mode, "total": len(items), "first_batch": labels.FIRST_BATCH if mode == "queue" else 0,
            "rubric_version": transcript.rubric_version(), "questions": questions(), "policy": transcript.policy()}
    return items, meta, runs


def write(mode: str, out_dir: Path | str, queue: list[tuple[str, str, int]] | None = None) -> tuple[Path, int, str]:
    out = blind_guard.outside_repo(out_dir)
    items, meta, runs = build(mode, queue)
    blind_guard.check([items, meta], runs=runs)
    out.mkdir(parents=True, exist_ok=True)
    (out / "views.json").write_text("[\n" + ",\n".join(json.dumps(x, ensure_ascii=False) for x in items) + "\n]\n")
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n")
    return out, len(items), meta["rubric_version"]


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2:
        raise SystemExit("Usage: export.py sample|queue OUT_DIR (a folder outside the repo)")
    sealed_guard.install()
    out, n, rubric = write(args[0], args[1])
    print(f"Wrote {n} view(s) for mode {args[0]}: {(out / 'views.json').stat().st_size:,} bytes, rubric {rubric}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
