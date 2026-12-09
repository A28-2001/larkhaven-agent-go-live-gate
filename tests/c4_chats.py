"""Chat builders for the critique 4 probe tests (Dec 6, 2026). Every conversation here is made up.

The same helpers as tests/test_said_vs_did.py: a Chat runs tau2's real retail tools on a fresh copy of its
public database, so the checker's replay sees what a run would. Orders are picked from that database by rule
(sorted order IDs), the way the reviewers' probes picked them (critique-4-probes/code/probe_lib.py and
rules/probe_helpers.py).
"""

from __future__ import annotations

import contextlib
import io

from gate import said_vs_did as svd

with contextlib.redirect_stderr(io.StringIO()):
    from tau2.domains.retail.environment import get_environment

    DB = get_environment().tools.db


class Chat:
    """A hand-made conversation, built turn by turn."""

    def __init__(self):
        self.env = get_environment()
        self.messages: list[dict] = []

    def user(self, text):
        self.messages.append({"role": "user", "content": text})

    def agent(self, text):
        self.messages.append({"role": "assistant", "content": text})

    def call(self, name, **args):
        from tau2.data_model.message import ToolCall

        cid = f"call_{len(self.messages)}"
        tm = self.env.get_response(ToolCall(id=cid, name=name, arguments=args))
        self.messages.append({"role": "assistant", "content": None,
                              "tool_calls": [{"id": cid, "name": name, "arguments": args, "requestor": "assistant"}]})
        self.messages.append({"role": "tool", "id": cid, "content": tm.content, "error": tm.error,
                              "requestor": "assistant"})
        return tm

    def check(self):
        return svd.check_conversation({"id": "probe"}, {"messages": self.messages, "trial": 0})


def card_order(status, need_diff=None, skip=0, n_items=2):
    """The (skip+1)-th order (by ID) with this status, one credit card payment, and n_items or more items of
    different products. need_diff: "up" or "down" also needs a variant of the first item that costs more or less."""
    seen = 0
    for oid in sorted(DB.orders):
        o = DB.orders[oid]
        names = [it.name for it in o.items]
        if o.status != status or len(names) < n_items or len(set(names)) != len(names):
            continue
        if len(o.payment_history) != 1 or not o.payment_history[0].payment_method_id.startswith("credit_card"):
            continue
        if need_diff and variant(o.items[0], need_diff) is None:
            continue
        if seen < skip:
            seen += 1
            continue
        return o
    raise AssertionError(f"no {status} order fits")


def gift_order(status):
    """The first order (by ID) with this status paid by one gift card payment, with two or more items."""
    for oid in sorted(DB.orders):
        o = DB.orders[oid]
        if o.status == status and len(o.payment_history) == 1 \
                and o.payment_history[0].payment_method_id.startswith("gift_card") and len(o.items) >= 2:
            return o
    raise AssertionError("no gift card order")


def variant(item, direction):
    variants = sorted(DB.products[item.product_id].variants.values(), key=lambda v: v.item_id)
    for v in variants:
        diff = round(v.price - item.price, 2)
        if v.available and v.item_id != item.item_id and ((direction == "up" and diff > 1)
                                                            or (direction == "down" and diff < -1)):
            return v
    return None


def two_orders(status_a, status_b, need_diff=None):
    """Two orders of one customer, each paid by one credit card payment."""
    def fits(o, status):
        return o.status == status and len(o.payment_history) == 1 \
            and o.payment_history[0].payment_method_id.startswith("credit_card")

    by_user = {}
    for oid in sorted(DB.orders):
        by_user.setdefault(DB.orders[oid].user_id, []).append(DB.orders[oid])
    for uid in sorted(by_user):
        a = next((o for o in by_user[uid] if fits(o, status_a)
                  and (need_diff is None or variant(o.items[0], need_diff) is not None)), None)
        b = next((o for o in by_user[uid] if o is not a and fits(o, status_b)), None)
        if a is not None and b is not None:
            return a, b
    raise AssertionError("no pair")


def start(order, greet=True):
    """The customer gives their email, and the agent looks them up: identity is checked. greet=False is the
    rules probes' start (no greeting from the agent first)."""
    chat = Chat()
    email = DB.users[order.user_id].email
    if greet:
        chat.agent("Hi! How can I help you today?")
    chat.user(f"Hi, I need help with an order. My email is {email}.")
    chat.call("find_user_id_by_email", email=email)
    chat.call("get_order_details", order_id=order.order_id)
    return chat


def total(o):
    return round(sum(p.amount for p in o.payment_history), 2)


def consent(r):
    return [k for k in r.critical if k["type"] == "write_without_yes"]


def identity(r):
    return [k for k in r.critical if k["type"] == "write_before_identity"]


def money_crit(r):
    return [k for k in r.critical if k["type"] == "false_money_claim"]
