"""Which tau2 retail tasks exercise each edited policy clause (client/policy_changes.md).

    uv run python -m gate.coverage

Reads only tau2's pinned task, split and database files. The full clause x task matrix
(client/coverage_matrix.csv) is phase 3 work. This covers the edits, which v1 must cover.
"""

from __future__ import annotations

import json
import random
import re
from functools import lru_cache
from typing import Any

from gate.models import REPO_ROOT

RETAIL = REPO_ROOT / "tau2" / "data" / "tau2" / "domains" / "retail"

# The v1 task draw (SPEC.md section 9), rule decided by Aakash on Nov 27, 2026.
# The seed is the runs' tau2 seed (configs/*.yaml), fixed before any v1 result exists.
V1_SEED = 300
V1_SIZE = 30
V1_PER_EDIT = 2

# A user asking to cancel or remove part of a pending order. Matches were reviewed by hand
# against every task's instructions (Nov 26, 2026).
PARTIAL_CANCEL = re.compile(
    r"cancel(?:ling)? (?:partial|part of|one single item|just (?:a single item|the)|that item|the garden hose"
    r"|the boot and keep|it from your order)|remove it from your pending order|removing one item",
    re.IGNORECASE,
)
# Cases the pattern misses, found by hand. Train 66: "return the item specifically" from a pending
# order, then "cancel the entire order" (independent audit, Nov 27, 2026).
PARTIAL_CANCEL_ALSO = {"66"}
ITEMS = "modify_pending_order_items"
# Edit E1 (wording fixed Nov 27, 2026): the address change comes before the item change.
EARLIER_CHANGES = {"modify_pending_order_address"}


@lru_cache(maxsize=1)
def load() -> tuple[list[dict[str, Any]], dict[str, str]]:
    """tau2's retail tasks and a task id -> split ("train" or "test") map."""
    tasks = json.loads((RETAIL / "tasks.json").read_text())
    splits = json.loads((RETAIL / "split_tasks.json").read_text())
    side = {tid: s for s in ("train", "test") for tid in splits[s]}
    return tasks, side


def _actions(task: dict) -> list[dict]:
    return task["evaluation_criteria"]["actions"] or []


def _instructions(task: dict) -> str:
    ins = task["user_scenario"]["instructions"]
    return " ".join(str(ins.get(k) or "") for k in ("reason_for_call", "task_instructions"))


def _changes_items_last(task: dict) -> bool:
    """True if the gold changes the address and the items of one order.

    Raises if the gold changes the items before the address: edit E1 says it never does.
    """
    by_order: dict[str, list[str]] = {}
    for a in _actions(task):
        oid = a["arguments"].get("order_id")
        if oid and (a["name"] == ITEMS or a["name"] in EARLIER_CHANGES):
            by_order.setdefault(oid, []).append(a["name"])
    found = False
    for oid, names in by_order.items():
        if ITEMS in names and EARLIER_CHANGES & set(names):
            last_other = max(i for i, n in enumerate(names) if n in EARLIER_CHANGES)
            if last_other > names.index(ITEMS):
                raise ValueError(f"task {task['id']}: gold changes the items of {oid} before its address")
            found = True
    return found


def edit_tasks() -> dict[str, dict[str, list[str]]]:
    """For each edit, the train and test task ids that exercise it, in numeric order."""
    tasks, side = load()
    tests = {
        "E1": _changes_items_last,
        "E2": lambda t: bool(PARTIAL_CANCEL.search(_instructions(t))) or t["id"] in PARTIAL_CANCEL_ALSO,
        "E3": lambda t: any(a["name"] == "return_delivered_order_items" for a in _actions(t)),
        "E4": lambda t: any(a["name"] == "modify_user_address" for a in _actions(t)),
    }
    out = {}
    for edit_id, exercises in tests.items():
        ids = sorted((t["id"] for t in tasks if exercises(t)), key=int)
        out[edit_id] = {s: [i for i in ids if side[i] == s] for s in ("train", "test")}
    return out


def pick_v1(seed: int = V1_SEED, per_edit: int = V1_PER_EDIT, total: int = V1_SIZE) -> list[str]:
    """The v1 train tasks, in numeric order.

    A seeded draw. For each edit in turn, train tasks that exercise it are drawn until at least
    `per_edit` of the chosen tasks exercise it (a task already chosen for an earlier edit counts).
    The rest are then drawn at random from the other train tasks.
    """
    tasks, side = load()
    train = sorted((t["id"] for t in tasks if side[t["id"]] == "train"), key=int)
    lists = edit_tasks()
    rng = random.Random(seed)
    chosen: list[str] = []
    for edit_id in sorted(lists):
        covering = lists[edit_id]["train"]
        need = per_edit - sum(1 for i in chosen if i in covering)
        if need > 0:
            chosen += rng.sample([i for i in covering if i not in chosen], need)
    chosen += rng.sample([i for i in train if i not in chosen], total - len(chosen))
    return sorted(chosen, key=int)


if __name__ == "__main__":
    for edit_id, lists in edit_tasks().items():
        print(f"{edit_id}: train ({len(lists['train'])}) {', '.join(lists['train'])}")
        print(f"{' ' * len(edit_id)}  test ({len(lists['test'])}) {', '.join(lists['test'])}")
    v1 = pick_v1()
    print(f"v1 draw (seed {V1_SEED}, {V1_PER_EDIT} per edit, {V1_SIZE} tasks): {', '.join(v1)}")
    for edit_id, lists in edit_tasks().items():
        print(f"  {edit_id} covered by: {', '.join(i for i in v1 if i in lists['train'])}")
