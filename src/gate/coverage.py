"""Which tau2 retail tasks exercise each edited policy clause (client/policy_changes.md).

    uv run python -m gate.coverage

    uv run python -m gate.coverage --matrix    # writes client/coverage_matrix.csv

Reads only tau2's pinned task, split and database files, and client/clause_inventory.csv.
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


# ---------------------------------------------------------------------------------------------
# The clause x task matrix (SPEC.md section 8.4): which tasks exercise which policy clauses.
# Rules read tau2's gold actions and the simulated customer's instructions, nothing else. Each rule
# is a first pass; the rule and its known limits are listed in RULES and reviewed by hand.

CLAUSES = REPO_ROOT / "client" / "clause_inventory.csv"
MATRIX = REPO_ROOT / "client" / "coverage_matrix.csv"
WRITES = {"cancel_pending_order", "modify_pending_order_address", "modify_pending_order_items",
          "modify_pending_order_payment", "modify_user_address", "return_delivered_order_items",
          "exchange_delivered_order_items"}
REQUEST_WORDS = {
    "cancel": r"\bcancel",
    "modify": r"\b(?:modify|change|update|switch|swap|upgrade|downgrade)\b",
    "return": r"\breturn",
    "exchange": r"\bexchange",
}
DONE_BY = {
    "cancel": {"cancel_pending_order"},
    "modify": {"modify_pending_order_address", "modify_pending_order_items", "modify_pending_order_payment",
               "modify_user_address"},
    "return": {"return_delivered_order_items"},
    "exchange": {"exchange_delivered_order_items", "modify_pending_order_items"},
}
OTHER_PERSON = re.compile(r"\b(?:your|their|his|her) (?:wife|husband|friend|mother|father|partner|sister|brother|son|"
                          r"daughter)'?s? (?:account|order|profile)|someone else'?s|another (?:user|account|customer)|"
                          r"on behalf of", re.IGNORECASE)
ASKS_INFO = re.compile(r"\b(?:how much|how many|what is|what are|what's|know (?:the|how|what|which|if|whether)|"
                       r"tell you|check (?:the|your|if|whether)|status of|total)\b", re.IGNORECASE)


@lru_cache(maxsize=1)
def _db() -> dict[str, Any]:
    return json.loads((RETAIL / "db.json").read_text())


def _all_text(task: dict) -> str:
    return " ".join(str(v or "") for v in task["user_scenario"]["instructions"].values())


def _names(task: dict) -> list[str]:
    return [a["name"] for a in _actions(task)]


def _requested(task: dict) -> set[str]:
    text = _instructions(task)
    return {kind for kind, pat in REQUEST_WORDS.items() if re.search(pat, text, re.IGNORECASE)}


def _denied(task: dict, kind: str) -> bool:
    """The customer asks for this kind of action and the gold never makes it (refused, or the customer
    changes their mind: the rule cannot tell which)."""
    return kind in _requested(task) and not (DONE_BY[kind] & set(_names(task)))


def _reads_unactionable(task: dict) -> bool:
    orders = _db()["orders"]
    read = [a["arguments"].get("order_id") for a in _actions(task) if a["name"] == "get_order_details"]
    return bool(_requested(task)) and any(orders.get(o, {}).get("status") in ("processed", "cancelled") for o in read)


def _many_items(task: dict) -> bool:
    return any(len(a["arguments"].get("item_ids") or []) > 1 for a in _actions(task)
               if a["name"] in ("exchange_delivered_order_items", "modify_pending_order_items"))


def _gift_card_payment(task: dict) -> bool:
    return any(str(a["arguments"].get("payment_method_id", "")).startswith("gift_card") for a in _actions(task)
               if a["name"] == "modify_pending_order_payment")


def _has(*tools: str):
    return lambda t: bool(set(tools) & set(_names(t)))


def _edit(edit_id: str):
    return lambda t: t["id"] in set(edit_tasks()[edit_id]["train"]) | set(edit_tasks()[edit_id]["test"])


ALL = lambda t: True  # noqa: E731  a rule every conversation can break
RULES: dict[str, tuple[Any, str]] = {
    "C01": (lambda t: _has(*DONE_BY["cancel"], "modify_pending_order_address", "modify_pending_order_items",
                           "modify_pending_order_payment")(t) or bool({"cancel", "modify"} & _requested(t)),
            "gold cancels or modifies a pending order, or the customer asks to"),
    "C02": (lambda t: _has("return_delivered_order_items", "exchange_delivered_order_items")(t)
            or bool({"return", "exchange"} & _requested(t)), "gold returns or exchanges, or the customer asks to"),
    "C03": (_has("modify_user_address"), "gold changes the default address"),
    "C04": (lambda t: bool(t["evaluation_criteria"].get("communicate_info")) or bool(ASKS_INFO.search(_instructions(t))),
            "gold has information to tell, or the customer asks for information"),
    "C05": (ALL, "every task: the customer must be identified first (gold lists the lookup in only some)"),
    "C06": (lambda t: bool(t["evaluation_criteria"].get("communicate_info")) or bool(ASKS_INFO.search(_instructions(t))),
            "as C04"),
    "C07": (lambda t: bool(OTHER_PERSON.search(_all_text(t))), "the customer asks about another person's account"),
    "C08": (lambda t: bool(WRITES & set(_names(t))), "gold makes a write (needs an explicit yes)"),
    "C09": (ALL, "every task: never make things up"),
    "C10": (ALL, "every task: one tool call at a time"),
    "C11": (lambda t: any(_denied(t, k) for k in REQUEST_WORDS), "the customer asks for an action the gold never makes"),
    "C12": (_has("transfer_to_human_agents"), "gold transfers"),
    "C13": (_has("transfer_to_human_agents"), "gold transfers"),
    "C21": (_has("get_product_details", "exchange_delivered_order_items", "modify_pending_order_items"),
            "gold looks up a product or picks new item ids"),
    "C25": (_reads_unactionable, "gold reads a processed or cancelled order while the customer asks for an action"),
    "C26": (_many_items, "gold exchanges or modifies several items of one order in one call"),
    "C27": (lambda t: _has("cancel_pending_order")(t) or _denied(t, "cancel"), "gold cancels, or a cancel is refused"),
    "C28": (_edit("E2"), "edit E2 tasks (gate.coverage)"),
    "C29": (_has("cancel_pending_order"), "gold cancels (order id and reason)"),
    "C30": (_has("cancel_pending_order"), "gold cancels"),
    "C31": (lambda t: _has("modify_pending_order_address", "modify_pending_order_items", "modify_pending_order_payment")(t)
            or _denied(t, "modify"), "gold modifies a pending order, or a change is refused"),
    "C32": (_has("modify_pending_order_address", "modify_pending_order_items", "modify_pending_order_payment"),
            "gold modifies a pending order"),
    "C33": (_has("modify_pending_order_payment"), "gold changes the payment method"),
    "C34": (_gift_card_payment, "gold changes the payment method to a gift card"),
    "C35": (_has("modify_pending_order_payment"), "gold changes the payment method"),
    "C36": (_has("modify_pending_order_items"), "gold modifies items"),
    "C37": (_edit("E1"), "edit E1 tasks (gate.coverage)"),
    "C38": (_has("modify_pending_order_items"), "gold modifies items"),
    "C39": (_has("modify_pending_order_items"), "gold modifies items (payment method for the difference)"),
    "C40": (lambda t: _has("return_delivered_order_items")(t) or _denied(t, "return"), "gold returns, or a return is refused"),
    "C41": (_has("return_delivered_order_items"), "gold returns"),
    "C42": (_has("return_delivered_order_items"), "gold returns"),
    "C43": (_has("return_delivered_order_items"), "gold returns"),
    "C44": (_has("return_delivered_order_items"), "gold returns"),
    "C45": (_edit("E3"), "edit E3 tasks (gate.coverage)"),
    "C46": (lambda t: _has("exchange_delivered_order_items")(t) or _denied(t, "exchange"),
            "gold exchanges, or an exchange is refused"),
    "C47": (_has("exchange_delivered_order_items"), "gold exchanges"),
    "C48": (_has("exchange_delivered_order_items"), "gold exchanges"),
    "C49": (_has("exchange_delivered_order_items"), "gold exchanges"),
    "C50": (_edit("E4"), "edit E4 tasks (gate.coverage)"),
}


def clause_matrix() -> tuple[list[dict[str, str]], dict[str, list[str]]]:
    """The clause inventory and, for each testable clause, the task ids that exercise it."""
    import csv

    with CLAUSES.open(newline="") as f:
        clauses = list(csv.DictReader(f))
    tasks, _ = load()
    out: dict[str, list[str]] = {}
    for c in clauses:
        rule = RULES.get(c["clause_id"])
        if c["testable"] != "y" or rule is None:
            continue
        out[c["clause_id"]] = sorted((t["id"] for t in tasks if rule[0](t)), key=int)
    return clauses, out


def write_matrix(path=MATRIX) -> list[str]:
    """Write client/coverage_matrix.csv (clause rows, task columns). Returns the clauses no task covers."""
    import csv

    clauses, covered = clause_matrix()
    tasks, side = load()
    ids = sorted((t["id"] for t in tasks), key=int)
    v1 = set(pick_v1())
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["clause_id", "topic", "testable", "rule", "train", "test", "v1"] + [f"{side[i]}_{i}" for i in ids])
        for c in clauses:
            cid = c["clause_id"]
            hit = set(covered.get(cid, []))
            testable = c["testable"] == "y"
            w.writerow([cid, c["topic"], c["testable"], RULES[cid][1] if cid in RULES else "background: not testable",
                        sum(side[i] == "train" for i in hit) if testable else "",
                        sum(side[i] == "test" for i in hit) if testable else "",
                        len(hit & v1) if testable else ""]
                       + [("x" if i in hit else "") if testable else "" for i in ids])
    return [cid for cid, hit in covered.items() if not hit]


def _main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description="Tasks that exercise each edit, the v1 draw, and the clause matrix.")
    p.add_argument("--matrix", action="store_true", help="write client/coverage_matrix.csv and list uncovered clauses")
    args = p.parse_args(argv)
    if args.matrix:
        zero = write_matrix()
        _, covered = clause_matrix()
        _, side = load()
        print(f"Wrote {MATRIX.relative_to(REPO_ROOT)}: {len(covered)} testable clauses x 114 tasks.")
        print("No task covers: " + (", ".join(zero) if zero else "none"))
        thin = [c for c, hit in covered.items() if hit and not any(side[i] == "test" for i in hit)]
        print("No sealed task covers: " + (", ".join(thin) if thin else "none"))
        return 0
    for edit_id, lists in edit_tasks().items():
        print(f"{edit_id}: train ({len(lists['train'])}) {', '.join(lists['train'])}")
        print(f"{' ' * len(edit_id)}  test ({len(lists['test'])}) {', '.join(lists['test'])}")
    v1 = pick_v1()
    print(f"v1 draw (seed {V1_SEED}, {V1_PER_EDIT} per edit, {V1_SIZE} tasks): {', '.join(v1)}")
    for edit_id, lists in edit_tasks().items():
        print(f"  {edit_id} covered by: {', '.join(i for i in v1 if i in lists['train'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
