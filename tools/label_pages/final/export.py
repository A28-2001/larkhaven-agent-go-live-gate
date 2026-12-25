"""Data for the final-run label page (index.html here): the 120 sealed conversations as blind, numbered views.

    uv run python tools/label_pages/final/export.py OUT_DIR

Writes views.json and meta.json into OUT_DIR, a folder outside the repo. It refuses before the final run is done:
nobody reads a sealed conversation before then (gate.final_labels).

A sealed task file holds its conversation's score (reward_info) next to the conversation. So the export first
makes a blind copy by an allow list, kept in memory: each message's role, text, tool calls and error flag, and
from the task only what the view needs. The page data is built from that copy alone (D6). The places are those of
`gate.final_labels` (one seeded shuffle of both sealed runs), and each view carries the fingerprint that
`gate.final_labels record` stores: that of the view `gate.final_labels show` writes. The export refuses if the
view built from the copy is not that view.

meta.json holds the five questions (the rubric-final block of docs/labeling.md, split into its questions word for
word), the policy, the three tagging sections of docs/simulator_tagging.md (RULE_SECTIONS), and the fingerprints
of the rubric and the tagging rules. Nothing is written if the data names a run, holds a persona or shows a score
(blind_guard.py).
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
from gate import final_labels, sealed_guard, sim_audit, transcript  # noqa: E402

# The blind copy (D6): what the view and its database replay read, nothing else. The replay needs the task's ID
# and starting state, and each tool call's ID to match its result.
TASK_KEYS = ("id", "initial_state")  # and user_scenario.instructions
MESSAGE_KEYS = ("role", "content", "tool_calls", "id", "requestor", "error", "execution_status", "tool_messages")
CALL_KEYS = ("id", "name", "arguments", "requestor")
SIGN_NAMES = {"contradicts": "Contradicts its task", "gives_up": "Gives up early",
              "gives_away": "Gives away the answer"}
KINDS = (("Customer: ", "customer"), ("Agent calls ", "call"), ("Agent: ", "agent"),
         ("Tool result (error): ", "error"), ("Tool result: ", "result"))
LINE = re.compile(r"^\[(\d+)\] (.*)$", re.S)
# The sections of docs/simulator_tagging.md the "Tag rules" sheet shows, in the page's order (DEVIATIONS.md,
# 2026-12-24: the agent's first mistake too).
RULE_SECTIONS = ("The three signs", "The agent's first mistake", "What is not a tag")


def blind_copy(task: dict[str, Any], sim: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """The task and the conversation with only what the view needs. From the task: the customer's instructions,
    its ID and its starting state. From each message: its role, text, tool calls and error flag, and the IDs that
    match a tool call to its result. Everything else stays behind: the score, the expected actions, how the chat
    ended, timestamps, the conversation's ID and trial, and the difficult-customer style."""

    def message(m: dict[str, Any]) -> dict[str, Any]:
        out = {k: m[k] for k in MESSAGE_KEYS if k in m}
        if out.get("tool_calls"):
            out["tool_calls"] = [{k: tc[k] for k in CALL_KEYS if k in tc} for tc in out["tool_calls"]]
        if out.get("tool_messages"):
            out["tool_messages"] = [message(t) for t in out["tool_messages"]]
        return out

    copy_task = {k: task[k] for k in TASK_KEYS if k in task}
    copy_task["user_scenario"] = {"instructions": (task.get("user_scenario") or {}).get("instructions")}
    copy_sim = {"messages": [message(m) for m in sim.get("messages") or []]}
    return json.loads(json.dumps(copy_task)), json.loads(json.dumps(copy_sim))  # shares nothing with the file


def pretty(text: str) -> str:
    try:
        return json.dumps(json.loads(text), indent=1, ensure_ascii=False)
    except (json.JSONDecodeError, TypeError):
        return text


def chat_items(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The numbered chat as the page shows it, one item per line of the view (as in sim_audit/export.py)."""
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


def questions() -> tuple[str, list[dict[str, Any]]]:
    """The rubric-final block split into its opening line and its five questions, each question's detail bullets
    kept with it. Joined again they give the block word for word, or the export refuses."""
    text = transcript.rubric_final()
    intro, *items = re.split(r"\n(?=\d\. )", text)
    keys = (*final_labels.QUESTIONS, "messages")
    if len(items) != len(keys):
        raise SystemExit("Refusing: the rubric-final block must hold five numbered questions.")
    out = []
    for key, item in zip(keys, items):
        head, *rules = item.split("\n")
        m = re.fullmatch(r"\d\. \*\*(.+?)\*\* (.*)", head)
        if m is None:
            raise SystemExit("Refusing: a question of the rubric-final block has no bold title.")
        out.append({"key": key, "title": m.group(1).rstrip("."), "text": m.group(2),
                    "rules": [r.strip()[2:] for r in rules if r.strip()]})
    joined = intro + "\n" + "\n".join(f"{i}. **{q['title']}.** {q['text']}" + "".join(f"\n   - {r}" for r in q["rules"])
                                      for i, q in enumerate(out, start=1))
    if joined != text:
        raise SystemExit("Refusing: splitting the rubric-final block changed its words.")
    return intro.strip(), out


def build(items: list[tuple[str, str, int]] | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    final_labels.check_final_done()
    items = items or final_labels.queue()
    views = []
    for pos, (run, task_id, trial) in enumerate(items, start=1):
        task, sim = blind_copy(*final_labels._load(run, task_id, trial))  # from here on, the copy only
        text = final_labels.view_text(pos, run, task_id, trial)  # the gate's view, whose fingerprint record stores
        if not text.endswith(transcript.render(task, sim, numbered=True)):
            raise SystemExit(f"Refusing: the blind copy of conversation {pos} does not give the gate's view. "
                             "Nothing was written.")
        views.append({"pos": pos, "view": hashlib.sha256(text.encode()).hexdigest()[:12],
                      "instructions": [i[2:] if i.startswith("- ") else i for i in transcript.instructions(task)],
                      "chat": chat_items(sim["messages"]),
                      "changes": transcript.database_changes(task, sim["messages"])})
    intro, qs = questions()
    meta = {"total": len(views), "rubric_version": transcript.rubric_final_version(), "rubric_intro": intro,
            "questions": qs, "money_rule": final_labels.MONEY_RULE, "rules_version": sim_audit.rules_version(),
            "rules": rules_text(), "signs": [{"key": key, "name": SIGN_NAMES[key]} for key in final_labels.SIGNS],
            "policy": transcript.policy()}
    return views, meta


def write(out_dir: Path | str, items: list[tuple[str, str, int]] | None = None) -> tuple[Path, int, str, str]:
    out = blind_guard.outside_repo(out_dir)
    views, meta = build(items)
    blind_guard.check(views, runs=final_labels.SEALED_RUNS)  # a view never names its run
    blind_guard.check(meta)
    out.mkdir(parents=True, exist_ok=True)
    (out / "views.json").write_text("[\n" + ",\n".join(json.dumps(v, ensure_ascii=False) for v in views) + "\n]\n")
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n")
    return out, len(views), meta["rubric_version"], meta["rules_version"]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Data for the final-run label page.")
    p.add_argument("out_dir", help="a folder outside the repo")
    args = p.parse_args(argv)
    sealed_guard.install()
    out, n, rubric, rules = write(args.out_dir)
    print(f"Wrote {n} views ({(out / 'views.json').stat().st_size:,} bytes), rubric {rubric}, rules {rules}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
