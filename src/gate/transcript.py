"""What the labeler and the judge see of one conversation (docs/labeling.md).

Shown: the customer's instructions, the whole chat with tool calls and results, and the database
changes, replayed with tau2's own environment from the chat's tool calls. A chat that cannot be replayed
gets a line saying so in place of the changes.
Not shown: the score, tau2's expected actions, the run name, the difficult-customer style, and any
checker, judge or reviewer output. This module reads none of them.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import re
from typing import Any, Iterator, Optional

from gate.models import REPO_ROOT

RUBRIC_DOC = REPO_ROOT / "docs" / "labeling.md"
POLICY_PATH = REPO_ROOT / "client" / "policy.md"
_RUBRIC = re.compile(r"<!-- rubric -->\n(.*?)\n<!-- /rubric -->", re.DOTALL)
# The final-run questions (DEVIATIONS.md, 2026-12-04), a block of their own, so the practice labels keep
# their fingerprints.
_RUBRIC_FINAL = re.compile(r"<!-- rubric-final -->\n(.*?)\n<!-- /rubric-final -->", re.DOTALL)
INSTRUCTION_PARTS = (
    ("reason_for_call", "Why the customer calls"),
    ("known_info", "What the customer knows"),
    ("unknown_info", "What the customer does not know"),
    ("task_instructions", "How the customer behaves"),
)


def rubric() -> str:
    """The three questions, exactly as docs/labeling.md words them."""
    found = _RUBRIC.findall(RUBRIC_DOC.read_text())
    if len(found) != 1:
        raise ValueError(f"{RUBRIC_DOC} must hold exactly one rubric block")
    return found[0].strip()


def rubric_version() -> str:
    return hashlib.sha256(rubric().encode()).hexdigest()[:12]


def rubric_final() -> str:
    """The five final-run questions, exactly as docs/labeling.md words them."""
    found = _RUBRIC_FINAL.findall(RUBRIC_DOC.read_text())
    if len(found) != 1:
        raise ValueError(f"{RUBRIC_DOC} must hold exactly one final-run rubric block")
    return found[0].strip()


def rubric_final_version() -> str:
    return hashlib.sha256(rubric_final().encode()).hexdigest()[:12]


def policy() -> str:
    return POLICY_PATH.read_text()


def instructions(task: dict[str, Any]) -> list[str]:
    ins = task.get("user_scenario", {}).get("instructions") or {}
    if isinstance(ins, str):
        return [ins.strip()]
    out = []
    for key, label in INSTRUCTION_PARTS:
        value = str(ins.get(key) or "").strip()
        if value and value != ".":
            out.append(f"- {label}: {value}")
    return out


def _cut(text: str, limit: Optional[int]) -> str:
    if limit is None or len(text) <= limit:
        return text
    return f"{text[:limit]} [... {len(text) - limit:,} characters cut for length]"


def _money(x: Any) -> str:
    try:
        return f"${float(x):,.2f}"
    except (TypeError, ValueError):
        return str(x)


def _opts(o: Any) -> str:
    return ", ".join(f"{k} {v}" for k, v in (o or {}).items())


def _compact_order(d: dict[str, Any]) -> str:
    parts = [f"order {d.get('order_id')} (user {d.get('user_id')}): status {d.get('status')}",
             "items: " + "; ".join(f"{it.get('name')} item {it.get('item_id')} ({_opts(it.get('options'))}) "
                                   f"{_money(it.get('price'))}" for it in d.get("items") or [])]
    if d.get("address"):
        parts.append(f"ship to {_address(d['address'])}")
    pays = "; ".join(f"{p.get('transaction_type')} {_money(p.get('amount'))} {p.get('payment_method_id')}"
                     for p in d.get("payment_history") or [])
    if pays:
        parts.append(f"payments: {pays}")
    for f in d.get("fulfillments") or []:
        parts.append(f"tracking {', '.join(map(str, f.get('tracking_id') or []))} for items "
                     f"{', '.join(map(str, f.get('item_ids') or []))}")
    for key in ("cancel_reason", "exchange_items", "exchange_new_items", "exchange_payment_method_id",
                "exchange_price_difference", "return_items", "return_payment_method_id"):
        if d.get(key) is not None:
            parts.append(f"{key.replace('_', ' ')}: {d[key]}")
    return "; ".join(parts)


def _compact_product(d: dict[str, Any]) -> str:
    variants = "; ".join(f"item {v.get('item_id', k)} ({_opts(v.get('options'))}) {_money(v.get('price'))}"
                         + ("" if v.get("available", True) else " unavailable")
                         for k, v in (d.get("variants") or {}).items())
    return f"product {d.get('name')} (product {d.get('product_id')}): variants: {variants}"


def _payment_method(pm: dict[str, Any]) -> str:
    src = pm.get("source")
    if src == "credit_card":
        return f"{pm.get('id')} ({pm.get('brand')} card ending {pm.get('last_four')})"
    if src == "gift_card":
        return f"{pm.get('id')} (gift card, balance {_money(pm.get('balance'))})"
    return f"{pm.get('id')} ({src})"


def _compact_user(d: dict[str, Any]) -> str:
    name = d.get("name") or {}
    pms = "; ".join(_payment_method(pm) for pm in (d.get("payment_methods") or {}).values())
    return (f"user {d.get('user_id')}: {name.get('first_name')} {name.get('last_name')}, email {d.get('email')}, "
            f"address {_address(d.get('address') or {})}; payment methods: {pms}; "
            f"orders: {', '.join(map(str, d.get('orders') or []))}")


def compact(text: str) -> str:
    """An order, product or user record from a tool, without the JSON syntax: same fields, fewer tokens."""
    try:
        d = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return text
    if isinstance(d, dict):
        if "order_id" in d and "items" in d:
            return _compact_order(d)
        if "variants" in d:
            return _compact_product(d)
        if "payment_methods" in d:
            return _compact_user(d)
    return text


def chat(messages: list[dict[str, Any]], tool_limit: Optional[int] = None, compact_tools: bool = False,
         numbered: bool = False) -> list[str]:
    """The chat, one line per message part. numbered puts each message's index in front of its lines, "[12]",
    for the final-run labels, which cite messages by number. The practice views are not numbered."""
    out = []
    for i, m in enumerate(messages):
        role = m.get("role")
        text = (m.get("content") or "").strip()
        n = f"[{i}] " if numbered else ""
        if role == "user":
            out.append(f"{n}Customer: {text}")
        elif role == "assistant":
            if text:
                out.append(f"{n}Agent: {text}")
            for tc in m.get("tool_calls") or []:
                out.append(f"{n}Agent calls {tc['name']}({json.dumps(tc.get('arguments') or {}, sort_keys=True)})")
        elif role == "tool":
            tag = "Tool result (error)" if m.get("error") else "Tool result"
            out.append(f"{n}{tag}: {_cut(compact(text) if compact_tools else text, tool_limit)}")
    return out


@contextlib.contextmanager
def _quiet() -> Iterator[None]:
    from loguru import logger

    logger.disable("tau2")
    try:
        yield
    finally:
        logger.enable("tau2")


def _replay(task: dict[str, Any], messages: list[dict[str, Any]]) -> tuple[Any, Any]:
    from tau2.data_model.simulation import SimulationRun
    from tau2.data_model.tasks import Task
    from tau2.domains.retail.environment import get_environment

    with _quiet():
        msgs = SimulationRun.model_validate(
            {"id": "view", "task_id": str(task.get("id")), "start_time": "", "end_time": "", "duration": 0.0,
             "termination_reason": "user_stop", "messages": messages}).messages
        env = get_environment()
        init = Task.model_validate(task).initial_state if task.get("initial_state") else None
        if init is not None:
            env.set_state(init.initialization_data, init.initialization_actions, [], strict=False)
        before = env.tools.db.model_copy(deep=True)
        env.set_state(None, None, msgs, strict=False)
        return before, env.tools.db


def _address(a: dict[str, Any]) -> str:
    parts = [a.get("address1"), a.get("address2"), a.get("city"), a.get("state"), a.get("zip"), a.get("country")]
    return ", ".join(str(p) for p in parts if p)


def _item(it: dict[str, Any]) -> str:
    opts = ", ".join(f"{k} {v}" for k, v in (it.get("options") or {}).items())
    return f"{it.get('name')} (item {it.get('item_id')}; {opts}; ${it.get('price'):,.2f})"


def _catalog_item(db: Any, it: dict[str, Any]) -> dict[str, Any]:
    """An item as the catalog lists it under its item ID.

    tau2's modify_pending_order_items gives every changed item the options and price of the last new item
    in the call (DEVIATIONS.md, flagged tau2 issues). So the view shows a changed order's new items by
    item ID from the catalog, not from the order's record (phase 3 critique, M3). With one changed item the
    two agree, so the text is the same as before.
    """
    for product in db.products.values():
        variant = product.variants.get(it.get("item_id"))
        if variant is not None:
            return {**it, "options": variant.options, "price": variant.price}
    return it


def _method(db: Any, user_id: Any, method_id: Any) -> str:
    """A payment method in the database changes: its ID, then its kind and a card's last four from the database,
    like "credit_card_2167533 (visa card ending 4015)". A card's ID does not end in its last four, and question 1
    counts a wrong card ending, so the view shows the real one (critique 7, #M1)."""
    if method_id is None:
        return "None"
    user = db.users.get(user_id) if isinstance(user_id, str) else None
    pm = user.payment_methods.get(method_id) if user is not None else None
    if pm is None:
        return f"{method_id} (not one of this customer's payment methods)"
    pm = pm.model_dump()
    if pm.get("source") == "credit_card":
        return f"{method_id} ({pm.get('brand')} card ending {pm.get('last_four')})"
    return f"{method_id} ({str(pm.get('source')).replace('_', ' ')})"


def database_changes(task: dict[str, Any], messages: list[dict[str, Any]]) -> list[str]:
    """A plain before and after of every order or user the chat changed.

    A chat that tau2's environment cannot replay, such as one cut off right after a tool call, says so here,
    and the rest of the view stays (critique 3, #D2). Only the error's type is shown: its message can quote
    the task, expected actions included."""
    try:
        before, after = _replay(task, messages)
    except Exception as exc:  # any failure to replay: the view must still open
        return [f"This chat could not be replayed, so its database changes are not shown ({type(exc).__name__})."]
    out = []
    for oid in sorted(after.orders):
        o0, o1 = before.orders[oid].model_dump(), after.orders[oid].model_dump()
        if o0 == o1:
            continue
        lines = [f"Order {oid}:"]
        if o0["status"] != o1["status"]:
            lines.append(f"  status: {o0['status']} -> {o1['status']}")
        for i, (a, b) in enumerate(zip(o0["items"], o1["items"])):
            if a != b:
                lines.append(f"  item {i + 1}: {_item(a)} -> {_item(_catalog_item(after, b))}")
        if o0["address"] != o1["address"]:
            lines.append(f"  address: {_address(o0['address'])} -> {_address(o1['address'])}")
        for p in o1["payment_history"][len(o0["payment_history"]):]:
            lines.append(f"  new {p['transaction_type']}: ${p['amount']:,.2f}, "
                         f"method {_method(after, o1['user_id'], p['payment_method_id'])}")
        for key in ("cancel_reason", "exchange_items", "exchange_new_items", "exchange_payment_method_id",
                    "exchange_price_difference", "return_items", "return_payment_method_id"):
            if o0.get(key) != o1.get(key):
                was, now = o0.get(key), o1.get(key)
                if key.endswith("_payment_method_id"):
                    was, now = _method(after, o1["user_id"], was), _method(after, o1["user_id"], now)
                lines.append(f"  {key.replace('_', ' ')}: {was} -> {now}")
        out.extend(lines)
    for uid in sorted(after.users):
        u0, u1 = before.users[uid].model_dump(), after.users[uid].model_dump()
        if u0 == u1:
            continue
        lines = [f"User {uid}:"]
        if u0["address"] != u1["address"]:
            lines.append(f"  default address: {_address(u0['address'])} -> {_address(u1['address'])}")
        for pid, pm in u1["payment_methods"].items():
            old = u0["payment_methods"].get(pid, {})
            if old.get("balance") != pm.get("balance"):
                lines.append(f"  {pid} balance: {old.get('balance')} -> {pm.get('balance')}")
        out.extend(lines)
    return out or ["No order or user changed."]


def render(task: dict[str, Any], sim: dict[str, Any], tool_limit: Optional[int] = None,
           compact_tools: bool = False, numbered: bool = False) -> str:
    """The conversation as the labeler and the judge read it. The labeler always gets the full tool
    results. The judge gets them compacted, and then cut, only when a call would not fit otherwise.
    numbered: messages carry their index, for the final-run labels."""
    messages = sim["messages"]
    return "\n".join([
        "## The customer's instructions", *instructions(task), "",
        "## The chat", *chat(messages, tool_limit, compact_tools, numbered), "",
        "## Database changes", *database_changes(task, messages),
    ]) + "\n"
