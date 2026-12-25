"""Data for the simulator audit page (index.html here): the first 20 audit conversations as blind, numbered views.

    uv run python tools/label_pages/sim_audit/export.py OUT_DIR
    uv run python tools/label_pages/sim_audit/export.py OUT_DIR --with-other-10

Writes views.json and meta.json into OUT_DIR, a folder outside the repo. The views are the ones
`gate.sim_audit show` writes, as JSON, each with the fingerprint of its text; meta.json holds the parts of
docs/simulator_tagging.md the tagger reads on the page, and their fingerprint. Publish index.html with these
two files. Nothing is written if the data names a run, holds a persona or shows a score (blind_guard.py).

If more than 2 of the first 20 count as tagged, the other 10 v1 practice conversations (positions 21 to 30) are
read too (DEVIATIONS.md, 2026-12-13). --with-other-10 then writes all 30. The first 20 views stay the same, so
the tags already saved on the page still match their views.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[2] / "src")]

import blind_guard  # noqa: E402
from gate import sealed_guard, sim_audit, transcript  # noqa: E402
from gate.final_labels import SIGNS  # noqa: E402

SIGN_NAMES = {"contradicts": "Contradicts its task", "gives_up": "Gives up early",
              "gives_away": "Gives away the answer"}
KINDS = (("Customer: ", "customer"), ("Agent calls ", "call"), ("Agent: ", "agent"),
         ("Tool result (error): ", "error"), ("Tool result: ", "result"))
LINE = re.compile(r"^\[(\d+)\] (.*)$", re.S)
# The sections of docs/simulator_tagging.md the "Tag rules" sheet shows, in the page's order (DEVIATIONS.md,
# 2026-12-24: the agent's first mistake too).
RULE_SECTIONS = ("The three signs", "The agent's first mistake", "What is not a tag")


def pretty(text: str) -> str:
    try:
        return json.dumps(json.loads(text), indent=1, ensure_ascii=False)
    except (json.JSONDecodeError, TypeError):
        return text


def chat_items(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for line in transcript.chat(messages, numbered=True):
        m = LINE.match(line)
        n, rest = int(m.group(1)), m.group(2)
        for prefix, kind in KINDS:
            if rest.startswith(prefix):
                text = rest[len(prefix):]
                out.append({"n": n, "k": kind, "t": pretty(text) if kind in ("result", "error") else text})
                break
        else:
            raise ValueError(f"unknown chat line: {rest[:40]!r}")
    return out


def rules_text() -> str:
    """The parts of docs/simulator_tagging.md the tagger needs while reading: the signs, the agent's first mistake
    and what is not a tag."""
    keep = []
    for part in re.split(r"(?m)^## ", sim_audit.RULES_DOC.read_text())[1:]:
        if part.split("\n", 1)[0].strip() in RULE_SECTIONS:
            keep.append("## " + part.strip())
    if len(keep) != len(RULE_SECTIONS):
        raise SystemExit(f"Refusing: docs/simulator_tagging.md must hold the sections {', '.join(RULE_SECTIONS)}.")
    return "\n\n".join(keep)


def build(with_other_10: bool = False) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    items = sim_audit.queue()
    views = []
    for pos, (task_id, trial) in enumerate(items if with_other_10 else items[: sim_audit.FIRST], start=1):
        task, sim = sim_audit._load(task_id, trial)
        views.append({"pos": pos,
                      "view": hashlib.sha256(sim_audit.view_text(pos, task_id, trial).encode()).hexdigest()[:12],
                      "instructions": [i[2:] if i.startswith("- ") else i for i in transcript.instructions(task)],
                      "chat": chat_items(sim["messages"]),
                      "changes": transcript.database_changes(task, sim["messages"])})
    meta = {"total": len(views), "rules_version": sim_audit.rules_version(), "rules": rules_text(),
            "signs": [{"key": key, "name": SIGN_NAMES[key]} for key in SIGNS]}
    return views, meta


def write(out_dir: Path | str, with_other_10: bool = False) -> tuple[Path, int, str]:
    out = blind_guard.outside_repo(out_dir)
    views, meta = build(with_other_10)
    blind_guard.check(views, runs=(sim_audit.RUN,))  # a view never names its run
    blind_guard.check(meta)  # the rules may: their example is "v1 practice task 20"
    out.mkdir(parents=True, exist_ok=True)
    (out / "views.json").write_text("[\n" + ",\n".join(json.dumps(v, ensure_ascii=False) for v in views) + "\n]\n")
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n")
    return out, len(views), meta["rules_version"]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Data for the simulator audit page.")
    p.add_argument("out_dir", help="a folder outside the repo")
    p.add_argument("--with-other-10", action="store_true",
                   help="all 30: also the other 10 v1 practice conversations (positions 21 to 30), read when more "
                        "than 2 of the first 20 count as tagged")
    args = p.parse_args(argv)
    sealed_guard.install()
    out, n, rules = write(args.out_dir, with_other_10=args.with_other_10)
    print(f"Wrote {n} views ({(out / 'views.json').stat().st_size:,} bytes), rules {rules}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
