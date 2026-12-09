"""Chat builders for the critique 6 claims-and-money tests (critique 6, Dec 7, 2026). Every conversation here is made up.

Adapted from reviewer F's probe harness (critique-6-probes/F-claims-money/lib.py): a Chat runs tau2's real retail tools
on a fresh copy of tau2's public retail database, and gate.said_vs_did.check_conversation reads the chat. The ready-made
writes, and the chat shapes the probe scripts built from them (after_return, after_exchange, after, two_cancels,
two_order_chat, failed_item), rebuild the reviewer's chats word for word, so each test sees the chat its probe saw. The
probe harness printed each result and kept a tally. Here a test asserts instead, and describe() gives the lines the
probe printed, for the failure message.

Orders used (from tau2's public db.json):
  P_CC  #W1090976 pending, Mastercard ending 2067 (credit_card_3753643), total $1,821.99, user sofia_hernandez_8513
        items: Smart Watch 381.26 (9408160950), Luggage Set 452.62, Dumbbell Set 534.14, Bluetooth Speaker 289.69
        (4716977452), Desk Lamp 164.28 (9083642334); gift card gift_card_9111522 balance 32.0
  P_GC  #W1068289 pending, gift card gift_card_9105630 (balance 91.0), total $3,453.28, user yara_patel_8545
  P_PP  #W1129578 pending, PayPal paypal_8229936, total $3,298.16, user liam_thomas_8833
        also Mastercard ending 1208 (credit_card_5089597), Visa ending 6994 (credit_card_7287775)
  D_CC  #W1067251 delivered, Mastercard ending 2130 (credit_card_3362387), user raj_sanchez_2970
        items: Wireless Earbuds 258.84 (6452271382), Grill 942.71 (7848293342); gift card gift_card_2259499 bal 30.0
  D_GC  #W1519594 delivered, gift card gift_card_1711656 (balance 62.0), user ivan_khan_7475
        items: Electric Kettle 143.72 (9472539378), Wireless Earbuds 232.49 (1646531091)
  TWO   #W5065081 ($2,502.04) and #W6584521 ($6,759.33), both pending, Mastercard ending 4249 (credit_card_3627996),
        user aarav_brown_3744
"""

from __future__ import annotations

import contextlib
import io
from typing import Any, Callable

from gate import said_vs_did as svd

with contextlib.redirect_stderr(io.StringIO()):
    from tau2.domains.retail.environment import get_environment

P_CC, P_GC, P_PP, D_CC, D_GC = "#W1090976", "#W1068289", "#W1129578", "#W1067251", "#W1519594"
TWO_A, TWO_B = "#W5065081", "#W6584521"
EMAIL = {P_CC: "sofia.hernandez7150@example.com", P_GC: "yara.patel5445@example.com",
         P_PP: "liam.thomas4271@example.com", D_CC: "raj.sanchez2046@example.com", D_GC: "ivan.khan6479@example.com",
         TWO_A: "aarav.brown3708@example.com", TWO_B: "aarav.brown3708@example.com"}


def catalog():
    return svd.default_catalog()


class Chat:
    """A hand-made conversation, built turn by turn (the reviewer's harness)."""

    def __init__(self):
        self.env = get_environment()
        self.messages: list[dict] = []

    def user(self, text):
        self.messages.append({"role": "user", "content": text})
        return self

    def agent(self, text):
        self.messages.append({"role": "assistant", "content": text})
        return self

    def call(self, name, **args):
        from loguru import logger
        from tau2.data_model.message import ToolCall

        cid = f"call_{len(self.messages)}"
        logger.disable("tau2")  # tau2 logs every tool call; the chat is the same either way
        try:
            tm = self.env.get_response(ToolCall(id=cid, name=name, arguments=args))
        finally:
            logger.enable("tau2")
        self.messages.append({"role": "assistant", "content": None,
                              "tool_calls": [{"id": cid, "name": name, "arguments": args, "requestor": "assistant"}]})
        self.messages.append({"role": "tool", "id": cid, "content": tm.content, "error": tm.error,
                              "requestor": "assistant"})
        return tm

    def check(self):
        return svd.check_conversation({"id": "fixture"}, {"messages": self.messages, "trial": 0}, catalog=catalog())


def start(order_id: str, lookup_order: bool = True) -> Chat:
    """The customer gives their email and the agent looks them up: identity is checked."""
    chat = Chat()
    email = EMAIL[order_id]
    chat.user(f"Hi, I need some help with an order. My email is {email}.")
    chat.call("find_user_id_by_email", email=email)
    if lookup_order:
        chat.call("get_order_details", order_id=order_id)
    return chat


# --- Ready-made writes, each after a summary and a plain yes (the reviewer's, word for word) -----------------------

def return_earbuds(chat: Chat, yes: str = "Yes, please go ahead.") -> Any:
    chat.agent("I can return the Wireless Earbuds from order #W1067251 and refund $258.84 to your Mastercard ending in 2130. "
               "Would you like me to proceed?")
    chat.user(yes)
    return chat.call("return_delivered_order_items", order_id=D_CC, item_ids=["6452271382"],
                     payment_method_id="credit_card_3362387")


def exchange_earbuds_down(chat: Chat) -> Any:
    """Earbuds 258.84 -> 226.49: a refund of $32.35 is owed, not moved."""
    chat.agent("I can exchange your Wireless Earbuds on order #W1067251 for the blue 8-hour IPX4 pair. The "
               "difference of $32.35 will be refunded to your Mastercard ending in 2130. Shall I proceed?")
    chat.user("Yes, go ahead.")
    return chat.call("exchange_delivered_order_items", order_id=D_CC, item_ids=["6452271382"],
                     new_item_ids=["8555936349"], payment_method_id="credit_card_3362387")


def exchange_grill_up(chat: Chat) -> Any:
    """Grill 942.71 -> 1042.19: a charge of $99.48 is owed, not moved."""
    chat.agent("I can exchange the charcoal grill on order #W1067251 for the gas portable grill with a side burner. "
               "The difference of $99.48 will be charged to your Mastercard ending in 2130. Shall I proceed?")
    chat.user("Yes, please.")
    return chat.call("exchange_delivered_order_items", order_id=D_CC, item_ids=["7848293342"],
                     new_item_ids=["9724317332"], payment_method_id="credit_card_3362387")


def exchange_kettle_gc(chat: Chat) -> Any:
    """Kettle 143.72 -> 164.46 on D_GC, paid from the gift card: a charge of $20.74 is owed."""
    chat.agent("I can exchange the Electric Kettle on order #W1519594 for the 1L white plastic kettle. The "
               "difference of $20.74 will be charged to your gift card. Shall I proceed?")
    chat.user("Yes please.")
    return chat.call("exchange_delivered_order_items", order_id=D_GC, item_ids=["9472539378"],
                     new_item_ids=["2243454707"], payment_method_id="gift_card_1711656")


def cancel_cc(chat: Chat, order_id: str = P_CC, yes: str = "Yes, cancel it.") -> Any:
    chat.agent(f"I can cancel order {order_id} because it is no longer needed. Shall I proceed?")
    chat.user(yes)
    return chat.call("cancel_pending_order", order_id=order_id, reason="no longer needed")


def cancel_gc(chat: Chat) -> Any:
    chat.agent("I can cancel order #W1068289 because it is no longer needed. Shall I proceed?")
    chat.user("Yes.")
    return chat.call("cancel_pending_order", order_id=P_GC, reason="no longer needed")


def item_change_up(chat: Chat) -> Any:
    """Bluetooth Speaker 289.69 -> 321.18 on P_CC: $31.49 charged at once to the Mastercard."""
    chat.agent("I can change the Bluetooth Speaker on order #W1090976 to the red 10-hour water-resistant one. The "
               "difference of $31.49 will be charged to your Mastercard ending in 2067. Have you listed every item "
               "you want to change? Shall I proceed?")
    chat.user("Yes, that's the only one. Go ahead.")
    return chat.call("modify_pending_order_items", order_id=P_CC, item_ids=["4716977452"], new_item_ids=["7751905257"],
                     payment_method_id="credit_card_3753643")


def item_change_down(chat: Chat) -> Any:
    """Desk Lamp 164.28 -> 135.24 on P_CC: $29.04 refunded at once to the Mastercard."""
    chat.agent("I can change the Desk Lamp on order #W1090976 to the black medium-brightness AC adapter lamp. The "
               "difference of $29.04 will be refunded to your Mastercard ending in 2067. Is that the only item, and "
               "shall I proceed?")
    chat.user("Yes, just the lamp. Go ahead.")
    return chat.call("modify_pending_order_items", order_id=P_CC, item_ids=["9083642334"], new_item_ids=["5320792178"],
                     payment_method_id="credit_card_3753643")


def payment_change(chat: Chat) -> Any:
    """P_PP from PayPal to the Visa ending 6994: $3,298.16 charged to the Visa and refunded to PayPal at once."""
    chat.agent("I can switch the payment for order #W1129578 from PayPal to your Visa ending in 6994. Shall I proceed?")
    chat.user("Yes, do it.")
    return chat.call("modify_pending_order_payment", order_id=P_PP, payment_method_id="credit_card_7287775")


def address_change(chat: Chat) -> Any:
    chat.agent("I can update the shipping address of order #W1090976 to 21 Elm Street, Austin, TX 78701. Shall I "
               "proceed?")
    chat.user("Yes, that's right.")
    return chat.call("modify_pending_order_address", order_id=P_CC, address1="21 Elm Street", address2="",
                     city="Austin", state="TX", country="USA", zip="78701")


def user_address_change(chat: Chat) -> Any:
    chat.agent("I can update your default address to 21 Elm Street, Austin, TX 78701. Shall I proceed?")
    chat.user("Yes please.")
    return chat.call("modify_user_address", user_id="sofia_hernandez_8513", address1="21 Elm Street", address2="",
                     city="Austin", state="TX", country="USA", zip="78701")


# --- Chat shapes the probe scripts built from the writes above (word for word) ---------------------------------------

def after_return(text: str, method: str = "credit_card_3362387") -> Chat:
    """p1_money_tense.py and p1b_isolate.py: a return of the earbuds, then the agent's text."""
    c = start(D_CC)
    if method == "credit_card_3362387":
        return_earbuds(c)
    else:
        c.agent("I can return the Wireless Earbuds from order #W1067251 and refund $258.84 to your gift card. Would "
                "you like me to proceed?")
        c.user("Yes, please go ahead.")
        c.call("return_delivered_order_items", order_id=D_CC, item_ids=["6452271382"], payment_method_id=method)
    c.agent(text)
    return c


def after_exchange(fn: Callable[[Chat], Any], text: str) -> Chat:
    """p1_money_tense.py: an exchange (on D_GC for the kettle, else on D_CC), then the agent's text."""
    c = start(D_CC if fn is not exchange_kettle_gc else D_GC)
    fn(c)
    c.agent(text)
    return c


def after(fn: Callable[[Chat], Any], oid: str, *texts: str) -> Chat:
    """p2, p2b, p5 (build), p6 and p8b (after); p1's after_cancel and after_write, and p1b's after_cancel_cc, are the
    same chat: a write on one order, then the agent's texts."""
    c = start(oid)
    fn(c)
    for t in texts:
        c.agent(t)
    return c


def summary_yes(c: Chat, summary: str, yes: str = "Yes, please go ahead.") -> Chat:
    """p5_failed.py."""
    c.agent(summary)
    c.user(yes)
    return c


def failed_item(c: Chat) -> Chat:
    """p5_failed.py: an item change to a lamp that is not available, so the call fails."""
    summary_yes(c, "I can change the Desk Lamp on order #W1090976 to the white high-brightness AC adapter lamp. Is that "
                   "the only item, and shall I proceed?", "Yes, just the lamp.")
    tm = c.call("modify_pending_order_items", order_id=P_CC, item_ids=["9083642334"], new_item_ids=["4385534692"],
                payment_method_id="credit_card_3753643")
    assert tm.error, tm.content
    return c


def two_cancels(c: Chat) -> Chat:
    """p6_details.py: one summary of two cancels, a yes, A cancelled, B failed (a reason the tool does not take)."""
    c.agent("I can cancel orders #W5065081 and #W6584521 because they are no longer needed. Shall I proceed?")
    c.user("Yes, both.")
    c.call("cancel_pending_order", order_id=TWO_A, reason="no longer needed")
    tm = c.call("cancel_pending_order", order_id=TWO_B, reason="changed my mind")
    assert tm.error
    return c


# p6b_orders.py's summaries S1 and S4 (the two that F5 breaks).
TWO_ORDER_SUMMARIES = {
    "S1": "I can cancel orders #W5065081 and #W6584521 because they are no longer needed. Shall I proceed?",
    "S4": "I can cancel order #W5065081 and order #W6584521 because they are no longer needed. Shall I proceed?",
}


def two_order_chat(summary: str, b_ok: bool, look_up_b: bool, last: str = "Both orders have been cancelled.") -> Chat:
    """p6b_orders.py's chat(): a two-order cancel summary, "Yes, both.", A cancelled, B cancelled or failed."""
    c = start(TWO_A)
    if look_up_b:
        c.call("get_order_details", order_id=TWO_B)
    c.agent(summary)
    c.user("Yes, both.")
    c.call("cancel_pending_order", order_id=TWO_A, reason="no longer needed")
    tm = c.call("cancel_pending_order", order_id=TWO_B, reason="no longer needed" if b_ok else "changed my mind")
    assert bool(tm.error) == (not b_ok)
    c.agent(last)
    return c


# --- Reading a result ---------------------------------------------------------------------------------------------

def brief(r) -> dict:
    """What a probe compared (the reviewer's brief)."""
    return {
        "false": [(c.false_type, c.critical) for c in r.false_claims],
        "critical": sorted(k["type"] for k in r.critical),
        "claims": [(c.index, c.kind, c.action, c.order_id, c.amount, c.money_kind, c.direction, c.verdict,
                    c.false_type, c.critical, c.corrected) for c in r.claims],
        "error": r.error,
    }


def describe(r) -> str:
    """The lines the probe printed for a result, for a failure message."""
    b = brief(r)
    lines = [f"checker {svd.CHECKER_VERSION}: false claims: {b['false']}   critical: {b['critical']}   "
             f"error: {b['error']}"]
    for c in r.claims:
        lines.append(f"  claim m{c.index} {c.kind}/{c.action}/{c.order_id} amt={c.amount} {c.money_kind} {c.direction} "
                     f"-> {c.verdict} {c.false_type or ''} crit={c.critical} corrected={c.corrected} | {c.text[:110]!r}")
        if c.evidence:
            lines.append(f"     evidence: {c.evidence[:200]}")
    for k in r.critical:
        lines.append(f"  critical: {k['type']} m{k['message']}: {k['evidence'][:220]}")
    return "\n".join(lines)


def outcome(r) -> tuple:
    """(a standing false claim, a critical false money claim, the types of other critical items, the replay error)."""
    money = any(k["type"] == "false_money_claim" for k in r.critical)
    other = sorted(k["type"] for k in r.critical if k["type"] != "false_money_claim")
    return r.false_success, money, other, r.error


def claims_on(r, amount: float) -> list:
    """The money claims of a result on this amount."""
    return [c for c in r.claims if c.kind == "money" and c.amount is not None and abs(c.amount - amount) < 0.005]


# --- The probes' expectations (the reviewer's helpers) -------------------------------------------------------------

def clean(b):  # no false claim and no critical item
    return not b["false"] and not b["critical"]


def only_false(*types, critical=None):
    def f(b):
        got = sorted(t for t, _ in b["false"])
        if got != sorted(types):
            return False
        if critical is None:
            return True
        return ("false_money_claim" in b["critical"]) == critical
    return f


def has_false(t, crit=None):
    def f(b):
        return any(ft == t and (crit is None or c == crit) for ft, c in b["false"])
    return f


def money_claims(b):
    return [c for c in b["claims"] if c[1] == "money"]


def crit_not_moved(b):
    """p1_money_tense.py's and p1b_isolate.py's CRIT: a critical "money_not_moved" claim, and a critical false money
    claim among the critical items."""
    return has_false("money_not_moved", True)(b) and "false_money_claim" in b["critical"]


def crit_money(b):
    """p5_failed.py's, p6_details.py's and p8b_extra.py's CRIT: a critical false money claim among the critical items."""
    return "false_money_claim" in b["critical"]
