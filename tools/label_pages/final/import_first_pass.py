"""Record the first pass from the final-run label page with `gate.final_labels record`, after checking every record.

    uv run python tools/label_pages/final/import_first_pass.py PULL --check
    uv run python tools/label_pages/final/import_first_pass.py PULL --backup BACKUP_FILE

PULL is the file the page's "Download my answers" button saves (one JSON list of records), or the page's saved
documents (collection `answers`, fNN.json), pulled by a helper agent when the button cannot save there
(page_docs.py says how they may come). Both give the same records. A record is {pos, view, rubric, rules,
false_success_claim, false_money_claim, identity_violation, write_without_yes, messages, none, tags, agent_mistake,
opened, completed, saved}. agent_mistake is the agent's first mistake as typed, "" when the record has no tags
(DEVIATIONS.md, 2026-12-24).

A record the page calls unfinished is left for later and counted, as the page and `gate.final_labels status
--export` count it (gate.final_labels.page_left): an answer to questions 1 to 4 that is not yes or no, a yes to
question 2 under a no to question 1 (MONEY_RULE), no message numbers or not agent ones, neither tags nor "no
sign", a tag the page's own tag check refuses (critique 7, #D4, #CL8), or tags without a valid note of the
agent's first mistake. Every other record is checked first, with the checks `gate.final_labels record` applies:
its place in the pass, the view it was answered on (the fingerprint of the view `gate.final_labels show`
writes), the rubric and the tagging rules it was answered under, the message numbers, "no sign" or tags, each by
the tag rules, and the agent's first mistake, noted only with tags. If one check fails, nothing is recorded: a
tag the page takes and `record` refuses (D6) is one. A conversation recorded already the same way, its note of
the agent's first mistake included, is skipped. One
recorded already that the page now shows otherwise, with other answers or unfinished again (an answer changed to
unsure, say), is named as changed and not recorded again: the gate keeps what was recorded, and the other records
are recorded (critique 7, #D2, #M4, #CS5). Only a deliberate `gate.final_labels record --replace` changes a
recorded conversation, and that is refused once the first pass is committed. --check records nothing. Before
recording, the labels file is copied to BACKUP_FILE.

When a conversation's answers are recorded, a row is added to data/labels/final_times.jsonl: its place, its view
fingerprint, the three times the page kept (first opened, first complete, last saved, in UTC from the phone) and
the import's UTC. The times are for the memo only: the gate never reads the file, and a later pull never changes
a row. An answer counts when it is recorded here, not when it was given on the page.

Prints counts and places only: never an answer, a quote, a run or a task. Import after every session.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Optional

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[2] / "src")]

from page_docs import read_docs  # noqa: E402
from gate import final_labels as fl  # noqa: E402
from gate import sealed_guard, sim_audit, transcript  # noqa: E402

TIMES_NAME = "final_times.jsonl"  # next to the labels file
TIMES = ("opened", "completed", "saved")
Items = list[tuple[str, str, int]]


def _checked(record: dict[str, Any], task: dict[str, Any], sim: dict[str, Any]) -> tuple[Any, Any, Any, list[str]]:
    """The message numbers, the tags and the agent's first mistake as `record` keeps them, and what is wrong (kinds
    of problem only)."""
    why, messages, tags = [], None, record.get("tags") or []
    given = str(record.get("messages") or "").strip()
    if not given:
        why.append("give the message numbers, or none")
    else:
        try:
            messages = fl.parse_messages(given)
        except SystemExit:
            why.append("the message numbers are not numbers, or none")
        else:
            try:
                fl._check_messages(messages, sim)
            except SystemExit:  # its message names a message number: kinds only here
                messages = None
                why.append("a message number is not an agent message to the customer")
    if (record.get("none") is True) == bool(tags) or not isinstance(tags, list):
        return messages, None, None, [*why, "give tags or no sign, one of the two"]
    try:
        checked = fl._check_tags(tags, task, sim)
    except (SystemExit, AttributeError):  # AttributeError: a tag that is not an object
        return messages, None, None, [*why, "a tag does not meet the tag rules (sign, message, quote, instruction)"]
    try:  # with tags the page has checked the note already, so here it is one typed without tags
        return messages, checked, fl.check_agent_mistake(checked, record.get("agent_mistake"), sim), why
    except SystemExit:  # its message may name a message number: kinds only here
        return messages, checked, None, [*why, "the first mistake is noted without tags, or is not an agent message, "
                                               "tool call or none"]


def plan(records: list[dict[str, Any]], items: Items, path: Path) -> dict[str, list]:
    """Sorts the records: to record, recorded already the same way, left for later (unfinished on the page),
    changed since they were recorded (place, how), complete on the page, and (place, problem)."""
    done, rubric, rules = fl.first_pass(path), transcript.rubric_final_version(), sim_audit.rules_version()
    out: dict[str, list] = {"todo": [], "same": [], "later": [], "changed": [], "complete": [], "problems": []}
    seen = set()
    for rec in records:
        n = rec["pos"]
        if not isinstance(n, int) or isinstance(n, bool) or not 1 <= n <= len(items):
            out["problems"].append((n, "no such place in the pass"))
            continue
        if n in seen:
            out["problems"].append((n, "comes twice"))
            continue
        seen.add(n)
        run, task_id, trial = key = items[n - 1]
        task, sim = fl._load(run, task_id, trial)
        old = done.get(key)
        if fl.page_left(rec, task, sim):  # unfinished on the page (critique 7, #D4, #CL8)
            if old is None:
                out["later"].append(n)
            else:  # an answer changed to unsure, say: the gate would keep the old one and say nothing (#M4, #CS5)
                out["changed"].append((n, "recorded already, and the page now calls it unfinished"))
            continue
        out["complete"].append(n)
        answers = {q: fl._yes_no(rec[q]) for q in fl.QUESTIONS}
        why = []
        if rec.get("rubric") != rubric:
            why.append("rubric differs")
        if rec.get("rules") != rules:
            why.append("tagging rules differ")
        if rec.get("view") != hashlib.sha256(fl.view_text(n, run, task_id, trial).encode()).hexdigest()[:12]:
            why.append("view differs")
        messages, tags, note, more = _checked(rec, task, sim)
        why += more
        if why:
            out["problems"].append((n, ", ".join(why)))
        elif old is None:
            out["todo"].append((rec, answers, messages, tags))
        elif ({q: old[q] for q in fl.QUESTIONS} == answers and old["messages"] == messages and old["tags"] == tags
              and old.get("agent_mistake") == note  # the same tags with another note are a change (2026-12-24)
              and old["view_sha256"] == rec["view"] and old["rubric_version"] == rubric):
            out["same"].append(n)
        else:  # named, and the rest are recorded (critique 7, #D2, #M4)
            out["changed"].append((n, "recorded already with other answers"))
    return out


def add_times(records: list[dict[str, Any]], times: Path, now: Optional[dt.datetime] = None) -> int:
    """One row per conversation, when its answers are first recorded. A row already there is never changed."""
    have = {json.loads(line)["pos"] for line in times.read_text().splitlines() if line.strip()} if times.is_file() \
        else set()
    utc = (now or dt.datetime.now(dt.timezone.utc)).isoformat(timespec="seconds")
    rows = [{"pos": r["pos"], "view": r["view"], **{t: r.get(t) if isinstance(r.get(t), str) else None for t in TIMES},
             "imported": utc} for r in records if r["pos"] not in have]
    if rows:
        times.parent.mkdir(parents=True, exist_ok=True)
        with times.open("a") as f:
            f.write("".join(json.dumps(row) + "\n" for row in rows))
    return len(rows)


def import_first_pass(records: list[dict[str, Any]], items: Optional[Items] = None, path: Optional[Path] = None,
                      backup: Optional[Path] = None, check_only: bool = False,
                      now: Optional[dt.datetime] = None) -> dict[str, int]:
    fl.check_final_done()
    items = items or fl.queue()
    path = path or fl.LABELS_PATH
    p = plan(records, items, path)
    for n, why in p["problems"]:
        print(f"{n} PROBLEM: {why}")
    for n, why in p["changed"]:
        print(f"{n} CHANGED: {why}. The gate keeps what was recorded.")
    if p["problems"]:
        raise SystemExit(f"Nothing recorded: {len(p['problems'])} of {len(records)} records have problems.")
    added = 0
    if p["todo"] and not check_only:
        if backup is None or backup.exists():
            raise SystemExit("Nothing recorded: give --backup, a new file for a copy of the labels file.")
        times = path.with_name(TIMES_NAME)
        labels_before = path.read_bytes() if path.exists() else None
        times_before = times.read_bytes() if times.exists() else None
        if labels_before is not None:
            shutil.copy2(path, backup)
        try:
            for rec, answers, messages, tags in p["todo"]:
                fl.record(rec["pos"], answers, messages, rec.get("tags") or [], items=items, path=path,
                          agent_mistake=rec.get("agent_mistake"))
            added = add_times([rec for rec, *_ in p["todo"]], times, now)
        except BaseException:  # all or nothing, even if record refuses what the checks let through
            for f, before in ((path, labels_before), (times, times_before)):
                if before is None:
                    f.unlink(missing_ok=True)
                else:
                    f.write_bytes(before)
            raise
    return {"records": len(records), "complete": len(p["complete"]), "later": len(p["later"]),
            "changed": len(p["changed"]), "to_record": len(p["todo"]), "same": len(p["same"]),
            "recorded": 0 if check_only else len(p["todo"]), "times": added}


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Check and record the first pass from the final-run label page.")
    p.add_argument("pull", type=Path, help="the downloaded answers (one JSON file), or the pulled page documents: "
                                           "a folder of fNN.json or one JSON file")
    p.add_argument("--check", action="store_true", help="check only, record nothing")
    p.add_argument("--backup", type=Path, help="a new file for a copy of the labels file before recording")
    args = p.parse_args(argv)
    sealed_guard.install()
    fl.check_final_done()
    items = fl.queue()
    records = read_docs(args.pull, "f")
    out = import_first_pass(records, items, backup=args.backup, check_only=args.check)
    print(f"Records: {out['records']}. Complete on the page: {out['complete']}. Left for later (unfinished on the "
          f"page): {out['later']}. Changed since recorded: {out['changed']}. To record: {out['to_record']}. "
          f"Recorded already: {out['same']}. Recorded now: {out['recorded']}. Times rows added: {out['times']}.")
    if out["changed"]:
        print("A changed place keeps its recorded answers. Only `gate.final_labels record --replace` changes them, "
              "and it is refused once the labels file is committed.")
    print(fl.status(items))
    print("\n".join(fl.deadline_lines()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
