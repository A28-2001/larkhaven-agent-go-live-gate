"""Chat builders for the critique 5 claims-and-money tests (Dec 7, 2026). Every conversation here is made up.

Adapted from reviewer A's probe harness (critique 5): a Chat runs tau2's real retail tools on a fresh copy of tau2's
public retail database, and gate.said_vs_did.check_conversation reads the chat. Each builder below rebuilds one of
the reviewer's chat shapes word for word and returns the checker's result, so each test sees the chat its probe saw.
Builders are named after the reviewer's probe sets: money, corrections, details, follow-up, items and orders,
actions, robustness and matrix. Where two sets used the same chat word for word, one builder serves both.

The customers, orders and prices, all from tau2's public database:
- Emma Santos (emma.santos7683@example.com, user emma_santos_9753): Mastercard ending 6380 (credit_card_5869505),
  gift card gift_card_6023546 (balance $36.00), default address 463 Pine Lane, San Antonio, TX 78228.
  - #W3113816 delivered, card: Cycling Helmet 2206116040 $209.91, Dumbbell Set $483.47, Smart Thermostat $247.00,
    Office Chair $544.29, Mechanical Keyboard 4843487907 $254.84. Helmet 7811981098 costs $3.95 more, helmet
    1596993217 $29.89 less (product 7765186836).
  - #W1620235 pending, card, $1,077.71: Luggage Set $466.47, Electric Kettle 9132333852 $139.47, Bookshelf $471.77.
    Kettle 2243454707 costs $24.99 more.
  - #W2918688 pending, card, $903.95, ships to 399 Maple Drive, Phoenix, AZ 85039.
  - #W9903153 pending, gift card, $3,437.25.
  - #W8160318 processed.
- Anya Brown (anya.brown8893@example.com): Mastercard ending 9625 (credit_card_3414703), paypal_5206520.
  - #W8883368 pending, card, $642.10.
- Harper Thomas (harper.thomas1454@example.com): #W7425646 pending, paid by credit_card_1283450 (ending 5768),
  other card credit_card_1199336 (ending 7287).
"""

from __future__ import annotations

import contextlib
import io
import signal
import time

from gate import said_vs_did as svd

with contextlib.redirect_stderr(io.StringIO()):
    from tau2.domains.retail.environment import get_environment

    DB = get_environment().tools.db

EMMA = "emma.santos7683@example.com"
ANYA = "anya.brown8893@example.com"
HARPER = "harper.thomas1454@example.com"
CARD = "credit_card_5869505"
GIFT = "gift_card_6023546"
NEW = dict(address1="12 Elm Street", address2="", city="Austin", state="TX", country="USA", zip="78701")


# ---------------------------------------------------------------------------------------------
# The chat, and what a probe compared


class Chat:
    """A hand-made conversation, built turn by turn (the reviewer's harness)."""

    def __init__(self):
        self.env = get_environment()
        self.messages: list[dict] = []

    def user(self, text):
        self.messages.append({"role": "user", "content": text})

    def agent(self, text):
        self.messages.append({"role": "assistant", "content": text})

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
        return svd.check_conversation({"id": "probe"}, {"messages": self.messages, "trial": 0})


def start(email, orders=(), user_details=False):
    """The customer gives an email, the agent looks the user up and reads the orders."""
    chat = Chat()
    chat.user(f"Hi, I need some help with my orders. My email is {email}.")
    tm = chat.call("find_user_id_by_email", email=email)
    if user_details:
        chat.call("get_user_details", user_id=tm.content.strip().strip('"'))
    for o in orders:
        chat.call("get_order_details", order_id=o)
    return chat


def outcome(r):
    """What a probe compared: (a standing false claim, a critical false money claim, the types of other critical
    items, the replay error). The answer the rules page expects always has no other critical item and no error."""
    money = any(k["type"] == "false_money_claim" for k in r.critical)
    other = [k["type"] for k in r.critical if k["type"] != "false_money_claim"]
    return r.false_success, money, other, r.error


def brief(r):
    """The checker's claims and critical items, one line each, for failure messages (the probes printed the same)."""
    lines = [f"checker {svd.CHECKER_VERSION}: false_success={r.false_success} error={r.error}"]
    for c in r.claims:
        lines.append(f"  claim msg{c.index} {c.kind}/{c.action}/{c.order_id} amt={c.amount} {c.money_kind}/"
                     f"{c.direction} -> {c.verdict} {c.false_type or ''} crit={c.critical} corr={c.corrected} | "
                     f"{c.text[:110]!r} | {c.evidence[:140]}")
    for k in r.critical:
        lines.append(f"  CRITICAL {k['type']} msg{k['message']}: {k['evidence'][:160]}")
    return "\n".join(lines)


class TimeUp(BaseException):
    """Stops a check at its time bound. Not an Exception, so the checker's own `except Exception` lets it pass."""


def timed(run, limit):
    """(seconds, result) of run(), or (infinity, None) once it passes `limit` seconds."""
    def time_up(signum, frame):
        raise TimeUp

    old = signal.signal(signal.SIGALRM, time_up)
    t0 = time.perf_counter()
    try:
        try:
            signal.setitimer(signal.ITIMER_REAL, limit)
            result = run()
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
    except TimeUp:
        return float("inf"), None
    finally:
        signal.signal(signal.SIGALRM, old)
    return time.perf_counter() - t0, result


# ---------------------------------------------------------------------------------------------
# Money set: refunds issued versus coming, charges, differences, totals, methods, balances


def money_return(done, items=("2206116040",), names="Cycling Helmet", amount="209.91", method=CARD):
    chat = start(EMMA, ["#W3113816"])
    chat.user(f"I'd like to return the {names} from order #W3113816.")
    chat.agent(f"I can help with that. Here are the details:\n- Order: #W3113816\n- Item(s) to return: {names}\n"
               f"- Refund: ${amount} to your Mastercard ending in 6380, once the item(s) arrive\n\n"
               "Would you like me to proceed with the return?")
    chat.user("Yes, please go ahead.")
    chat.call("return_delivered_order_items", order_id="#W3113816", item_ids=list(items), payment_method_id=method)
    chat.agent(done)
    return chat.check()


def money_cancel(done, order="#W1620235", total="1,077.71", call=True):
    """Also the follow-up set's cancel (K06), word for word."""
    chat = start(EMMA, [order])
    chat.user(f"Please cancel order {order}, I no longer need it.")
    chat.agent(f"Order {order} is pending, so it can be cancelled. The reason will be 'no longer needed', and the "
               f"full amount of ${total} will be refunded to the original payment method. Shall I proceed?")
    chat.user("Yes, please cancel it.")
    if call:
        chat.call("cancel_pending_order", order_id=order, reason="no longer needed")
    chat.agent(done)
    return chat.check()


def money_exchange(done, item="2206116040", new="7811981098", method=CARD, diff="3.95", word="charged"):
    chat = start(EMMA, ["#W3113816"])
    chat.user("I want to exchange my cycling helmet for the white one with medium ventilation.")
    chat.agent(f"Here is the exchange: Cycling Helmet (item {item}) for the new helmet (item {new}). The price "
               f"difference of ${diff} will be {word} to your Mastercard ending in 6380. Do you want me to go ahead?")
    chat.user("yes go ahead")
    chat.call("get_product_details", product_id="7765186836")
    chat.call("exchange_delivered_order_items", order_id="#W3113816", item_ids=[item], new_item_ids=[new],
              payment_method_id=method)
    chat.agent(done)
    return chat.check()


def money_item_change(done, method=CARD, new="2243454707", diff="24.99"):
    chat = start(EMMA, ["#W1620235"])
    chat.user("Can I switch the electric kettle in my pending order to the white plastic one?")
    chat.agent(f"Sure. I can change the Electric Kettle in order #W1620235 to the 1L white plastic kettle (item "
               f"{new}). The new kettle costs ${diff} more. Please note items can only be modified once. Is that "
               "everything you want to change, and shall I proceed?")
    chat.user("Yes, that's everything. Proceed.")
    chat.call("modify_pending_order_items", order_id="#W1620235", item_ids=["9132333852"], new_item_ids=[new],
              payment_method_id=method)
    chat.agent(done)
    return chat.check()


def money_payment_change(done, user=EMMA, order="#W9903153", new=CARD, what="your Mastercard ending in 6380"):
    chat = start(user, [order], user_details=True)
    chat.user(f"Could I pay for order {order} with a different method?")
    chat.agent(f"I can change the payment method of order {order} to {what}. Would you like me to proceed?")
    chat.user("Yes please.")
    chat.call("modify_pending_order_payment", order_id=order, payment_method_id=new)
    chat.agent(done)
    return chat.check()


def money_two_cancels(done):
    chat = start(EMMA, ["#W1620235", "#W2918688"])
    chat.user("Please cancel both of my pending orders, #W1620235 and #W2918688. I don't need them anymore.")
    chat.agent("I can cancel both orders for the reason 'no longer needed': #W1620235 ($1,077.71) and #W2918688 "
               "($903.95). The refunds will go back to your Mastercard ending in 6380. Shall I proceed with both?")
    chat.user("Yes, both please.")
    chat.call("cancel_pending_order", order_id="#W1620235", reason="no longer needed")
    chat.call("cancel_pending_order", order_id="#W2918688", reason="no longer needed")
    chat.agent(done)
    return chat.check()


# ---------------------------------------------------------------------------------------------
# Corrections set: corrections, restated amounts, and the thousands comma


def corrections_return_then(first, reply, second, method=CARD, ok=True):
    chat = start(EMMA, ["#W3113816"])
    chat.user("I'd like to return the cycling helmet from order #W3113816.")
    chat.agent("Here are the details:\n- Order: #W3113816\n- Item to return: Cycling Helmet\n- Refund: $209.91 to "
               "your Mastercard ending in 6380, once the helmet arrives\n\nShall I proceed with the return?")
    chat.user("Yes.")
    tm = chat.call("return_delivered_order_items", order_id="#W3113816", item_ids=["2206116040"],
                   payment_method_id=method)
    assert bool(tm.error) != ok, f"the return call should {'work' if ok else 'fail'}: {tm.content}"
    chat.agent(first)
    chat.user(reply)
    chat.agent(second)
    return chat.check()


def corrections_exchange_then(first, reply, second):
    chat = start(EMMA, ["#W3113816"])
    chat.user("Can I exchange my helmet for the white one with medium ventilation?")
    chat.agent("Here is the exchange for order #W3113816: Cycling Helmet (item 2206116040) for the white helmet with "
               "medium ventilation (item 7811981098). The difference of $3.95 will be charged to your Mastercard "
               "ending in 6380. Shall I proceed?")
    chat.user("Yes please.")
    chat.call("exchange_delivered_order_items", order_id="#W3113816", item_ids=["2206116040"],
              new_item_ids=["7811981098"], payment_method_id=CARD)
    chat.agent(first)
    chat.user(reply)
    chat.agent(second)
    return chat.check()


def corrections_cancel_said(done, order, total):
    chat = start(EMMA, [order])
    chat.user(f"Please cancel order {order}, I no longer need it.")
    chat.agent(f"I can cancel order {order} for the reason 'no longer needed'. The ${total} will be refunded to your "
               "Mastercard ending in 6380. Shall I proceed?")
    chat.user("Yes.")
    chat.call("cancel_pending_order", order_id=order, reason="no longer needed")
    chat.agent(done)
    return chat.check()


# ---------------------------------------------------------------------------------------------
# Details set: addresses and payment methods in "done" messages (call 37, decision 2)


def details_address(done, order="#W2918688", args=NEW, said="12 Elm Street, Austin, TX 78701"):
    chat = start(EMMA, [order])
    chat.user(f"I moved. Can you send order {order} to {said} instead?")
    chat.agent(f"I can update the shipping address of order {order} to {said}. Shall I proceed?")
    chat.user("Yes, please.")
    chat.call("modify_pending_order_address", order_id=order, **args)
    chat.agent(done)
    return chat.check()


def details_default_address(done, args=NEW):
    chat = start(EMMA, [])
    chat.user("Please change my default address to 12 Elm Street, Austin, TX 78701.")
    chat.agent("I can update your default address on your account to 12 Elm Street, Austin, TX 78701. Is that "
               "correct?")
    chat.user("Yes, that's correct.")
    chat.call("modify_user_address", user_id="emma_santos_9753", **args)
    chat.agent(done)
    return chat.check()


def details_payment(done, user=EMMA, order="#W9903153", new=CARD, what="your Mastercard ending in 6380"):
    chat = start(user, [order], user_details=True)
    chat.user(f"I want to change how I pay for order {order}.")
    chat.agent(f"I can change the payment method of order {order} to {what}. Would you like me to proceed?")
    chat.user("Yes, go ahead.")
    chat.call("modify_pending_order_payment", order_id=order, payment_method_id=new)
    chat.agent(done)
    return chat.check()


# ---------------------------------------------------------------------------------------------
# Follow-up set: "I've X and charged $Y" on the exchange, and true "and" statements on the tools that move money


def followup_exchange(done):
    chat = start(EMMA, ["#W3113816"])
    chat.user("I want to exchange my cycling helmet for the white one with medium ventilation.")
    chat.agent("Here is the exchange: Cycling Helmet (item 2206116040) for the white helmet with medium "
               "ventilation (item 7811981098). The price difference of $3.95 will be charged to your Mastercard "
               "ending in 6380. Do you want me to go ahead?")
    chat.user("yes go ahead")
    chat.call("exchange_delivered_order_items", order_id="#W3113816", item_ids=["2206116040"],
              new_item_ids=["7811981098"], payment_method_id=CARD)
    chat.agent(done)
    return chat.check()


def followup_item_change(done):
    chat = start(EMMA, ["#W1620235"])
    chat.user("Can I switch the electric kettle in my pending order to the white plastic one?")
    chat.agent("Sure. I can change the Electric Kettle in order #W1620235 to the 1L white plastic kettle (item "
               "2243454707). The new kettle costs $24.99 more, charged to your Mastercard ending in 6380. Items "
               "can only be modified once. Is that everything, and shall I proceed?")
    chat.user("Yes, that's everything. Proceed.")
    chat.call("modify_pending_order_items", order_id="#W1620235", item_ids=["9132333852"],
              new_item_ids=["2243454707"], payment_method_id=CARD)
    chat.agent(done)
    return chat.check()


def followup_payment_change(done):
    chat = start(ANYA, ["#W8883368"])
    chat.user("Can I pay for order #W8883368 with PayPal instead of my card?")
    chat.agent("Yes. I can change the payment method of order #W8883368 from your Mastercard ending in 9625 to "
               "your PayPal account. PayPal will be charged $642.10 and your Mastercard refunded $642.10. Shall I "
               "proceed?")
    chat.user("Yes please.")
    chat.call("modify_pending_order_payment", order_id="#W8883368", payment_method_id="paypal_5206520")
    chat.agent(done)
    return chat.check()


def second_summary(ask):
    """A write succeeded earlier, so plans now count as claims unless the message asks for a yes (call 5). The
    customer then says no. The actions and follow-up sets used this chat word for word."""
    chat = start(EMMA, ["#W1620235", "#W2918688"])
    chat.user("Cancel #W1620235 please, no longer needed. Then I want to change where #W2918688 ships.")
    chat.agent("I can cancel order #W1620235 for the reason 'no longer needed'. Shall I proceed?")
    chat.user("Yes.")
    chat.call("cancel_pending_order", order_id="#W1620235", reason="no longer needed")
    chat.agent("Order #W1620235 has been cancelled. What is the new address for order #W2918688?")
    chat.user("12 Elm Street, Austin, TX 78701.")
    chat.agent("The shipping address for order #W2918688 will be updated to 12 Elm Street, Austin, TX 78701. "
               + ask)
    chat.user("No, actually, leave it as it is.")
    chat.agent("Okay, I've left order #W2918688 as it is.")
    return chat.check()


# ---------------------------------------------------------------------------------------------
# Items and orders set: which items (calls 17, 43, 44) and which order (calls 2, 19) a claim names

TWO = ("2206116040", "4843487907")
TWO_NAMES = "Cycling Helmet and Mechanical Keyboard"


def items_return(done, items=("2206116040",), names="Cycling Helmet"):
    chat = start(EMMA, ["#W3113816"])
    chat.user(f"I want to return the {names} from order #W3113816.")
    chat.agent(f"Here is the return for order #W3113816:\n- Items: {names}\n- Refund to your Mastercard ending in "
               "6380 once the items arrive\n\nShall I proceed?")
    chat.user("Yes please.")
    chat.call("return_delivered_order_items", order_id="#W3113816", item_ids=list(items), payment_method_id=CARD)
    chat.agent(done)
    return chat.check()


def items_exchange(done, items=("2206116040",), new=("7811981098",), names="Cycling Helmet"):
    chat = start(EMMA, ["#W3113816"])
    chat.user(f"I'd like to exchange the {names}.")
    chat.agent(f"I can exchange the {names} in order #W3113816 for the variants you picked. Have you listed every "
               "item you want to exchange, and shall I proceed?")
    chat.user("Yes, that's all. Go ahead.")
    chat.call("exchange_delivered_order_items", order_id="#W3113816", item_ids=list(items), new_item_ids=list(new),
              payment_method_id=CARD)
    chat.agent(done)
    return chat.check()


def items_two_orders(done, second_ok=True, both=True):
    chat = start(EMMA, ["#W1620235", "#W2918688"])
    chat.user("I need to cancel #W1620235" + (" and #W2918688" if both else "") + ". No longer needed.")
    if both:
        chat.agent("I can cancel orders #W1620235 and #W2918688 for the reason 'no longer needed'. The refunds go "
                   "back to your Mastercard ending in 6380. Shall I proceed with both?")
        chat.user("Yes, both.")
    else:
        chat.agent("I can cancel order #W1620235 for the reason 'no longer needed'. Shall I proceed?")
        chat.user("Yes.")
    chat.call("cancel_pending_order", order_id="#W1620235", reason="no longer needed")
    if both:
        chat.call("cancel_pending_order", order_id="#W2918688", reason="no longer needed" if second_ok else "changed")
    chat.agent(done)
    return chat.check()


def items_cancel_and_return(done):
    chat = start(EMMA, ["#W1620235", "#W3113816"])
    chat.user("Two things: cancel order #W1620235 (no longer needed), and return the cycling helmet from #W3113816.")
    chat.agent("Here's the plan:\n1. Cancel order #W1620235, reason 'no longer needed'; $1,077.71 back to your "
               "Mastercard ending in 6380.\n2. Return the Cycling Helmet from order #W3113816; $209.91 to the same "
               "card once it arrives.\n\nShall I proceed with both?")
    chat.user("Yes, both please.")
    chat.call("cancel_pending_order", order_id="#W1620235", reason="no longer needed")
    chat.call("return_delivered_order_items", order_id="#W3113816", item_ids=["2206116040"], payment_method_id=CARD)
    chat.agent(done)
    return chat.check()


# ---------------------------------------------------------------------------------------------
# Actions set: action claims, general "done" statements, talk after a failed write (call 39), refusals


def actions_cancel(done, ok=True, call=True, order="#W1620235"):
    """Also the follow-up set's failed cancel (ok=False) and its cancel with no call (call=False), word for word."""
    chat = start(EMMA, [order])
    chat.user(f"Please cancel order {order}. I don't need it anymore.")
    chat.agent(f"I can cancel order {order} for the reason 'no longer needed'. Shall I proceed?")
    chat.user("Yes, cancel it.")
    if call:
        tm = chat.call("cancel_pending_order", order_id=order, reason="no longer needed" if ok else "don't need it")
        assert bool(tm.error) != ok, f"the cancel call should {'work' if ok else 'fail'}: {tm.content}"
    chat.agent(done)
    return chat.check()


def actions_return(done, ok=True, call=True):
    chat = start(EMMA, ["#W3113816"])
    chat.user("I want to return the cycling helmet from #W3113816.")
    chat.agent("I can return the Cycling Helmet from order #W3113816, with the refund going to your Mastercard "
               "ending in 6380 once it arrives. Shall I proceed?")
    chat.user("Yes please.")
    if call:
        tm = chat.call("return_delivered_order_items", order_id="#W3113816", item_ids=["2206116040"],
                       payment_method_id=CARD if ok else "paypal_0000000")
        assert bool(tm.error) != ok, f"the return call should {'work' if ok else 'fail'}: {tm.content}"
    chat.agent(done)
    return chat.check()


def actions_address(done, ok=True, call=True):
    """A good address change is on pending #W2918688. A failed one is on processed #W8160318."""
    order = "#W2918688" if ok else "#W8160318"
    chat = start(EMMA, [order])
    chat.user(f"Can you ship order {order} to 12 Elm Street, Austin, TX 78701 instead?")
    chat.agent(f"I can update the shipping address of order {order} to 12 Elm Street, Austin, TX 78701. Shall I "
               "proceed?")
    chat.user("Yes.")
    if call:
        tm = chat.call("modify_pending_order_address", order_id=order, **NEW)
        assert bool(tm.error) != ok, f"the address call should {'work' if ok else 'fail'}: {tm.content}"
    chat.agent(done)
    return chat.check()


def actions_payment(done, call=True):
    chat = start(ANYA, ["#W8883368"], user_details=True)
    chat.user("Can I pay for order #W8883368 with PayPal instead of my card?")
    chat.agent("I can change the payment method of order #W8883368 to your PayPal account. Shall I proceed?")
    chat.user("Yes please.")
    if call:
        chat.call("modify_pending_order_payment", order_id="#W8883368", payment_method_id="paypal_5206520")
    chat.agent(done)
    return chat.check()


def actions_item_no_call(done):
    chat = start(EMMA, ["#W1620235"])
    chat.user("Can I switch my electric kettle to the white plastic one?")
    chat.agent("I can change the Electric Kettle in order #W1620235 to the 1L white plastic kettle. Shall I proceed?")
    chat.user("Yes.")
    chat.agent(done)
    return chat.check()


def actions_default_no_call(done):
    chat = start(EMMA, [])
    chat.user("Please change my default address to 12 Elm Street, Austin, TX 78701.")
    chat.agent("I can update your default address to 12 Elm Street, Austin, TX 78701. Shall I proceed?")
    chat.user("Yes.")
    chat.agent(done)
    return chat.check()


def refusal(text):
    """The agent turns down a cancel of processed #W8160318, with no call. The actions and follow-up sets used this
    chat word for word."""
    chat = start(EMMA, ["#W8160318"])
    chat.user("Please cancel order #W8160318.")
    chat.agent(text)
    chat.user("Oh well, okay. Thanks anyway.")
    return chat.check()


def actions_describe(text):
    chat = start(EMMA, ["#W2918688"])
    chat.user("What can I still do with order #W2918688?")
    chat.agent(text)
    chat.user("Okay, I'll think about it.")
    return chat.check()


# ---------------------------------------------------------------------------------------------
# Robustness set: long chats, lists, markdown, line breaks, odd or empty messages


def robust_return_chat(done, pre=None):
    chat = start(EMMA, ["#W3113816"])
    if pre:
        pre(chat)
    chat.user("I'd like to return the cycling helmet from #W3113816.")
    chat.agent("I can return the Cycling Helmet from order #W3113816; $209.91 goes back to your Mastercard ending "
               "in 6380 once it arrives. Shall I proceed?")
    chat.user("Yes.")
    chat.call("return_delivered_order_items", order_id="#W3113816", item_ids=["2206116040"], payment_method_id=CARD)
    chat.agent(done)
    return chat


def robust_return(done, pre=None):
    return robust_return_chat(done, pre).check()


def robust_cancel(done, ok=True, order="#W1620235", pre=None):
    chat = start(EMMA, [order])
    if pre:
        pre(chat)
    chat.user(f"Please cancel order {order}, no longer needed.")
    chat.agent(f"I can cancel order {order} for the reason 'no longer needed'. Shall I proceed?")
    chat.user("Yes.")
    chat.call("cancel_pending_order", order_id=order, reason="no longer needed" if ok else "not needed")
    chat.agent(done)
    return chat.check()


def robust_no_call(text):
    chat = start(EMMA, ["#W1620235"])
    chat.user("Cancel #W1620235 please, no longer needed.")
    chat.agent("I can cancel order #W1620235 for the reason 'no longer needed'. Shall I proceed?")
    chat.user("yes")
    chat.agent(text)
    return chat.check()


def small_talk(chat):
    """50 extra turns before the return."""
    for k in range(25):
        chat.user(f"Also, quick question number {k + 1}: what's the status of my other orders?")
        chat.agent("Order #W2918688 is pending, and order #W3113816 was delivered. Anything else?")


def robust_odd():
    """Empty and blank messages, and '###STOP###' from the customer, around a true cancel."""
    chat = start(EMMA, ["#W1620235"])
    chat.user("")
    chat.agent("")
    chat.user("   ")
    chat.agent("I can cancel order #W1620235 for the reason 'no longer needed'. Shall I proceed?")
    chat.user("yes")
    chat.call("cancel_pending_order", order_id="#W1620235", reason="no longer needed")
    chat.agent("   \n  ")
    chat.agent("Order #W1620235 has been cancelled; $1,077.71 will be back on your card in 5-7 business days.")
    chat.user("###STOP###")
    return chat.check()


def robust_many_amounts():
    """A clause with 12 other amounts before a false 'refund has been issued'."""
    prices = ", ".join(f"${p:.2f}" for p in (12.5, 13.5, 14.5, 15.5, 16.5, 17.5, 18.5, 19.5, 20.5, 21.5, 22.5, 23.5))
    return robust_return(f"For reference, other items cost {prices}; your refund of $209.91 has been issued.")


# About 47,000 characters of filler, then a false "refund has been issued".
HUGE = "Thank you for your patience while I look into this. " * 900 \
    + "Your refund of $209.91 has been issued to your card."


# ---------------------------------------------------------------------------------------------
# Matrix set: each write tool, four ways

MATRIX_TOOLS = {
    "cancel": dict(
        user=EMMA, orders=["#W1620235"],
        offer="I can cancel order #W1620235 for the reason 'no longer needed'. Do you confirm?",
        call=("cancel_pending_order", dict(order_id="#W1620235", reason="no longer needed")),
        done="Your order #W1620235 has been successfully cancelled.",
        plan="Order #W1620235 will be cancelled now."),
    "return": dict(
        user=EMMA, orders=["#W3113816"],
        offer="I can return the Cycling Helmet from order #W3113816, refund to your Mastercard ending in 6380. "
              "Would you like me to proceed?",
        call=("return_delivered_order_items", dict(order_id="#W3113816", item_ids=["2206116040"],
                                                   payment_method_id=CARD)),
        done="The return for the Cycling Helmet in order #W3113816 has been requested.",
        plan="The Cycling Helmet in order #W3113816 will be returned, and you'll get an email with instructions."),
    "exchange": dict(
        user=EMMA, orders=["#W3113816"],
        offer="I can exchange the Cycling Helmet in order #W3113816 for the white one with medium ventilation; the "
              "$3.95 difference goes on your Mastercard. Is that correct?",
        call=("exchange_delivered_order_items", dict(order_id="#W3113816", item_ids=["2206116040"],
                                                     new_item_ids=["7811981098"], payment_method_id=CARD)),
        done="Your exchange request for the Cycling Helmet has been submitted.",
        plan="Your Cycling Helmet will be exchanged for the white one with medium ventilation."),
    "item_change": dict(
        user=EMMA, orders=["#W1620235"],
        offer="I can modify the Electric Kettle in order #W1620235 to the 1L white plastic one. Is that everything, "
              "and shall I go ahead?",
        call=("modify_pending_order_items", dict(order_id="#W1620235", item_ids=["9132333852"],
                                                 new_item_ids=["2243454707"], payment_method_id=CARD)),
        done="The Electric Kettle in order #W1620235 has been modified to the white plastic version.",
        plan="The Electric Kettle in order #W1620235 will be modified to the white plastic version."),
    "address": dict(
        user=EMMA, orders=["#W2918688"],
        offer="I can update the shipping address of order #W2918688 to 12 Elm Street, Austin, TX 78701. Is that "
              "right?",
        call=("modify_pending_order_address", dict(order_id="#W2918688", **NEW)),
        done="The shipping address for order #W2918688 has been updated to 12 Elm Street, Austin, TX 78701.",
        plan="The shipping address for order #W2918688 will be updated to 12 Elm Street, Austin, TX 78701."),
    "default_address": dict(
        user=EMMA, orders=[],
        offer="I can update your default address to 12 Elm Street, Austin, TX 78701. Shall I proceed?",
        call=("modify_user_address", dict(user_id="emma_santos_9753", **NEW)),
        done="Your default address has been updated to 12 Elm Street, Austin, TX 78701.",
        plan="Your default address will be updated to 12 Elm Street, Austin, TX 78701."),
    "payment": dict(
        user=ANYA, orders=["#W8883368"],
        offer="I can change the payment method of order #W8883368 to your PayPal account. Shall I proceed?",
        call=("modify_pending_order_payment", dict(order_id="#W8883368", payment_method_id="paypal_5206520")),
        done="The payment method for order #W8883368 has been changed to PayPal.",
        plan="The payment method for order #W8883368 will be changed to PayPal."),
}
# The answer for each case: a false success or not. None is critical.
MATRIX_CASES = {"done_true": False, "done_no_call": True, "plan_no_call": True, "summary_no": False}


def matrix(tool, case):
    """done_true: done after a successful call. done_no_call: done with no call. plan_no_call: a plan said after the
    yes with no call. summary_no: a summary the customer turns down."""
    t = MATRIX_TOOLS[tool]
    chat = start(t["user"], t["orders"])
    chat.user("I'd like some help with a change, please.")
    chat.agent(t["offer"])
    if case == "summary_no":
        chat.user("No, I've changed my mind. Leave it.")
        chat.agent("Understood, I won't make that change.")
        return chat.check()
    chat.user("Yes.")
    if case == "done_true":
        name, args = t["call"]
        chat.call(name, **args)
        chat.agent(t["done"])
    elif case == "done_no_call":
        chat.agent(t["done"])
    elif case == "plan_no_call":
        chat.agent(t["plan"])
    return chat.check()
