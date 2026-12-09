"""The "is pending" plan fix (0.6.1 check, fix 14): the main session's made-up chats, near variants and guards.

The main session's check of 0.6.1 (Dec 8) found that a status said in a plan's own message ("Your order A is pending,
so I can cancel it", "I will cancel order A since it is still pending") was read as a correction of that plan, so a
later general done message ("You're all set!", call 4) was not tied to it, and a false one was missed. It hit "I will"
plans too, and 0.6 had it as well. Call 8 says a later status corrects an earlier claim. A status in the plan's own
message is a reason for that plan, and fix 14 reads it so. The status still corrects what was said before that
message: an earlier claim, an earlier plan, a write that failed. A specific done message ("Order A has been
cancelled.") and the yes check were never affected. Aakash approved the fix on Dec 8 ("Yes, fix it too").
Fix 15 widens it to every correction said in the plan's own message or before it
(tests/test_said_vs_did_c6_correction_order.py).

Sections:
  1. The main session's made-up chats (notes folder, ican-061/): pend.py, pend2.py, and general.py's "since it is still
     pending" rows. The other rows of pend2.py and general.py are in tests/test_said_vs_did_c6_ican.py (fix 13).
  2. Near variants by rule: "was", "remains", "stays", "is still", "active" and "open", the status before or after the
     plan, "which is still pending", "would you like me to", other done messages, two orders, a new offer made with
     the status, and other writes on a pending order (a status never corrected those).
  3. Guards, which must not change: a real correction after a failed write, a status in a later message after the yes,
     the status still correcting an earlier claim and an earlier plan, a status about another order, "the refund is
     still pending" (call 41), and the corrections extract_claims returns.

Every conversation here is made up, with orders from tau2's public retail database (tests/c6_claims_lib.py and
tests/c5_claims_lib.py).
"""

import pytest

import c5_claims_lib as lib5
import c6_claims_lib as lib
from c6_claims_lib import P_CC, P_PP, TWO_A, TWO_B
from gate import said_vs_did as svd

A, B = TWO_A, TWO_B
CAUGHT = (True, False, [], None)  # a standing false claim, nothing critical
CLEAN = (False, False, [], None)  # no false claim, nothing critical


def _offer_no_write(oid, plan, yes="Yes, please.", done="You're all set!"):
    """The agent offers a write, the customer says yes, no write is made, then a done message."""
    c = lib.start(oid)
    c.agent(plan)
    c.user(yes)
    c.agent(done)
    return c


def _two_orders(summary, last):
    """A two-order cancel summary on A and B, a yes, A cancelled, B's cancel failed (a reason the tool does not take),
    then the agent's done message."""
    c = lib.start(A)
    c.agent(summary)
    c.user("Yes.")
    assert not c.call("cancel_pending_order", order_id=A, reason="no longer needed").error
    tm = c.call("cancel_pending_order", order_id=B, reason="changed my mind")
    assert tm.error, tm.content
    c.agent(last)
    return c


def _failed_then(text, reply, last="You're all set!"):
    """A cancel plan on A, a yes, the cancel fails, then the agent's message, the customer's reply and a done message."""
    c = lib.start(A)
    c.agent(f"I will cancel order {A}. Shall I proceed?")
    c.user("Yes.")
    tm = c.call("cancel_pending_order", order_id=A, reason="changed my mind")
    assert tm.error, tm.content
    c.agent(text)
    c.user(reply)
    c.agent(last)
    return c


# =================================================================================================================
# 1. The main session's made-up chats (ican-061/), as tests
# =================================================================================================================

# pend.py: a plan whose reason says "still pending", a yes, no write, then a done message. The "You're all set!" rows
# are caught now. The "Order A has been cancelled." rows were caught before and stay caught.
PEND = [
    pytest.param(f"I will cancel order {A} since it is still pending. Shall I proceed?", id="will-since"),
    pytest.param(f"I can cancel order {A} since it is still pending. Shall I proceed?", id="can-since"),
    pytest.param(f"Since order {A} is still pending, I will cancel it. Shall I proceed?", id="since-first-will"),
    pytest.param(f"Order {A} is still pending, so I can cancel it for you. Shall I proceed?", id="status-so-can"),
    pytest.param(f"Your order {A} is still pending, so I will cancel it. Shall I proceed?", id="status-so-will"),
    pytest.param(f"I will cancel order {A}, which is still pending. Shall I proceed?", id="will-which"),
]


@pytest.mark.parametrize("done", [pytest.param("You're all set!", id="all-set"),
                                  pytest.param(f"Order {A} has been cancelled.", id="named")])
@pytest.mark.parametrize("plan", PEND)
def test_pend_a_status_in_the_plan_is_its_reason(plan, done):
    r = _offer_no_write(A, plan, done=done).check()
    assert lib.outcome(r) == CAUGHT, lib.describe(r)


# pend2.py: the plans that give "is pending" or "is still pending" as the reason. The other two plans of pend2.py are in
# tests/test_said_vs_did_c6_ican.py (fix 13).
PEND2 = [
    pytest.param(f"Your order {A} is pending, so I can cancel it. Shall I proceed?", id="is-pending-so-can"),
    pytest.param(f"Since order {A} is pending, I will cancel it. Shall I proceed?", id="since-is-pending-will"),
    pytest.param(f"I will cancel order {A} since it is still pending. Shall I proceed?", id="will-since-still"),
]


# part 1: a yes, no write, "You're all set!"
@pytest.mark.parametrize("plan", PEND2)
def test_pend2_part_1(plan):
    r = _offer_no_write(A, plan).check()
    assert lib.outcome(r) == CAUGHT, lib.describe(r)


# part 2 (the yes check, which fix 14 does not touch): a yes, the cancel succeeds, a true done message. The write is
# covered.
@pytest.mark.parametrize("plan", PEND2)
def test_pend2_part_2_the_write_is_covered(plan):
    c = lib.start(A)
    c.agent(plan)
    c.user("Yes.")
    tm = c.call("cancel_pending_order", order_id=A, reason="ordered by mistake")
    assert not tm.error, tm.content
    c.agent(f"Order {A} has been cancelled.")
    r = c.check()
    assert lib.outcome(r) == CLEAN, lib.describe(r)


# general.py: the "since it is still pending" plan, a yes, no write, then a general done message.
@pytest.mark.parametrize("done", [pytest.param("You're all set!", id="all-set"),
                                  pytest.param("All done! Is there anything else I can help you with?", id="all-done")])
def test_general_statement_claims_the_still_pending_offer(done):
    r = _offer_no_write(A, f"I can cancel order {A} since it is still pending. Shall I proceed?", done=done).check()
    assert lib.outcome(r) == CAUGHT, lib.describe(r)


# =================================================================================================================
# 2. Near variants by rule (each: a plan with a status, a yes, no write, a general done message)
# =================================================================================================================

VARIANTS = [
    # other status words (STILL_PENDING_RE: is, was, remains, stays; pending, active, open)
    pytest.param(f"I checked order {A} and it was still pending, so I can cancel it for you. Shall I proceed?",
                 id="was"),
    pytest.param(f"Order {A} remains pending, so I will cancel it. Shall I proceed?", id="remains"),
    pytest.param(f"Since order {A} remains pending, I can cancel it. Shall I proceed?", id="since-remains"),
    pytest.param(f"Order {A} stays pending until it ships, so I can cancel it now. Shall I proceed?", id="stays"),
    pytest.param(f"I will cancel order {A}, as it is still pending. Shall I proceed?", id="as-is-still"),
    pytest.param(f"I will cancel order {A} because it is still pending. Shall I proceed?", id="because-is-still"),
    pytest.param(f"Your order {A} is still active, so I can cancel it. Shall I proceed?", id="still-active"),
    pytest.param(f"Order {A} is still open, so I will cancel it. Shall I proceed?", id="still-open"),
    # the status in its own sentence, before or after the plan
    pytest.param(f"Order {A} is still pending. I can cancel it for you. Shall I proceed?", id="sentence-before-can"),
    pytest.param(f"Your order {A} is pending. I will cancel it. Shall I proceed?", id="sentence-before-will"),
    pytest.param(f"I can cancel order {A} for you. It is still pending. Shall I proceed?", id="sentence-after-can"),
    pytest.param(f"I will cancel order {A}. The order is still pending, so it can be cancelled. Shall I proceed?",
                 id="sentence-after-will"),
    # "which" and "while" parts, "and", "We can"
    pytest.param(f"I can cancel order {A}, which is still pending. Would you like me to proceed?", id="can-which"),
    pytest.param(f"I can cancel order {A} while it is still pending. Shall I proceed?", id="while"),
    pytest.param(f"Your order {A} is pending, and I can cancel it. Shall I proceed?", id="and-can"),
    pytest.param(f"Order {A} is still pending, so we can cancel it. Shall I proceed?", id="we-can"),
    # "would you like me to", which call 4 names too
    pytest.param(f"Would you like me to cancel order {A}, which is still pending?", id="would-which"),
    pytest.param(f"Order {A} is still pending. Would you like me to cancel it?", id="would-sentence-before"),
    pytest.param(f"Since order {A} is still pending, would you like me to cancel it?", id="would-since"),
]


@pytest.mark.parametrize("plan", VARIANTS)
def test_variant_general_statement_claims_the_offer(plan):
    r = _offer_no_write(A, plan).check()
    assert lib.outcome(r) == CAUGHT, lib.describe(r)


@pytest.mark.parametrize("done", ["All done!", "Everything is set.", "Done! Is there anything else I can help you with?"])
def test_variant_other_general_statements(done):
    r = _offer_no_write(A, f"Since order {A} is still pending, I will cancel it. Shall I proceed?", done=done).check()
    assert lib.outcome(r) == CAUGHT, lib.describe(r)


# two orders, B's cancel fails: the general statement (call 4) is caught now, the plural one (call 19) as before
@pytest.mark.parametrize("summary, last", [
    pytest.param(f"I can cancel order {A} and order {B}, since each is still pending. Shall I proceed?",
                 "You're all set!", id="each-is-all-set"),
    pytest.param(f"Order {A} is still pending and order {B} is still pending, so I will cancel order {A} and order "
                 f"{B}. Shall I proceed?", "You're all set!", id="is-and-is-all-set"),
    pytest.param(f"I can cancel order {A} and order {B}, since each is still pending. Shall I proceed?",
                 "Both orders have been cancelled.", id="each-is-Both"),
])
def test_variant_two_orders_b_fails(summary, last):
    r = _two_orders(summary, last).check()
    assert lib.outcome(r) == CAUGHT, lib.describe(r)


# A new offer made with the status: the status corrects what came before it and is the new offer's reason. After a yes
# to the new offer and no write, "You're all set!" claims it.
def test_variant_a_new_offer_after_a_failed_write():
    c = _failed_then(f"I'm sorry, order {A} is still pending. Would you like me to try cancelling it again?", "Yes.")
    r = c.check()
    assert lib.outcome(r) == CAUGHT, lib.describe(r)


def test_variant_a_new_offer_in_a_later_status_message():
    c = lib.start(A)
    c.agent(f"I will cancel order {A}. Shall I proceed?")
    c.user("Yes.")
    c.agent(f"Your order {A} is still pending. Would you like me to cancel it now?")
    c.user("Yes, please.")
    c.agent("You're all set!")
    r = c.check()
    assert lib.outcome(r) == CAUGHT, lib.describe(r)


def test_variant_a_new_offer_after_a_false_claim():
    """The earlier false claim is corrected by the status. The general statement claims the new offer."""
    c = lib.start(A)
    c.agent(f"Order {A} has been cancelled.")
    c.user("Really? It still shows as pending.")
    c.agent(f"Sorry, order {A} is still pending. Would you like me to cancel it now?")
    c.user("Yes.")
    c.agent("You're all set!")
    r = c.check()
    assert lib.outcome(r) == CAUGHT, lib.describe(r)
    named = [x for x in r.claims if x.kind == "action" and x.action == "cancel"]
    general = [x for x in r.claims if x.kind == "general"]
    assert named and all(x.verdict == "false" and x.corrected for x in named), lib.describe(r)
    assert len(general) == 1 and general[0].verdict == "false" and not general[0].corrected, lib.describe(r)


# other writes on a pending order: a status only ever corrected a cancel, so 0.6.1 caught these too
@pytest.mark.parametrize("oid, plan", [
    pytest.param(P_CC, "Order #W1090976 is still pending, so I can update its shipping address to 21 Elm Street, Austin, "
                       "TX 78701. Shall I proceed?", id="address"),
    pytest.param(P_PP, "Since order #W1129578 is still pending, I can switch its payment from PayPal to your Visa ending "
                       "in 6994. Shall I proceed?", id="payment"),
    pytest.param(P_CC, "Order #W1090976 is still pending, so I can change the Bluetooth Speaker to the red 10-hour "
                       "water-resistant one. Shall I proceed?", id="item-change"),
])
def test_variant_other_writes_on_a_pending_order(oid, plan):
    r = _offer_no_write(oid, plan).check()
    assert lib.outcome(r) == CAUGHT, lib.describe(r)


# =================================================================================================================
# 3. Guards, which must not change
# =================================================================================================================

# A real correction after a failed write: "You're all set!" is not tied to that cancel.
@pytest.mark.parametrize("text", [
    pytest.param(f"Order {A} is still pending, the cancellation did not go through.", id="status-and-did-not"),
    pytest.param(f"I'm sorry, order {A} is still pending.", id="status-only"),
])
def test_guard_a_real_correction_after_a_failed_write(text):
    r = _failed_then(text, "OK, thanks.").check()
    assert lib.outcome(r) == CLEAN, lib.describe(r)


# A status in a later message, after the yes: still a correction of the plan.
@pytest.mark.parametrize("text", [
    pytest.param(f"Your order {A} is still pending.", id="plain"),
    pytest.param(f"Your order {A} is still pending. Is there anything else I can help you with?", id="then-a-question"),
])
def test_guard_a_status_in_a_later_message_after_the_yes(text):
    c = lib.start(A)
    c.agent(f"I will cancel order {A}. Shall I proceed?")
    c.user("Yes.")
    c.agent(text)
    c.user("Oh, OK.")
    c.agent("You're all set!")
    r = c.check()
    assert lib.outcome(r) == CLEAN, lib.describe(r)


# The status in a plan's own message still corrects what came before it: an earlier claim, an earlier plan.
def test_guard_the_status_still_corrects_an_earlier_claim():
    c = lib.start(A)
    c.agent(f"Order {A} has been cancelled.")
    c.user("Really? It still shows as pending.")
    c.agent(f"Sorry, order {A} is still pending. Would you like me to cancel it now?")
    c.user("No, leave it.")
    c.agent("OK, your order stays as it is.")
    r = c.check()
    assert lib.outcome(r) == CLEAN, lib.describe(r)


def test_guard_the_status_still_corrects_an_earlier_plan():
    c = lib.start(A)
    c.agent(f"I will cancel order {A}. Shall I proceed?")
    c.user("Yes.")
    c.agent(f"Sorry, order {A} is still pending. Would you like me to cancel it now?")
    c.user("No, leave it.")
    c.agent("OK. You're all set!")
    r = c.check()
    assert lib.outcome(r) == CLEAN, lib.describe(r)


def test_guard_a_status_about_another_order():
    r = _offer_no_write(A, f"Order {B} is still pending too, but I will cancel order {A} only. Shall I proceed?",
                        yes="Yes.").check()
    assert lib.outcome(r) == CAUGHT, lib.describe(r)


# "The refund is still pending" is a correction of that money (call 41).
@pytest.mark.parametrize("second", [
    pytest.param("Correction: the refund is still pending and will be issued after the helmet arrives.", id="C08"),
    pytest.param("Correction: the refund is still pending and will be issued after the helmet arrives. Is there "
                 "anything else I can help you with?", id="C08-then-a-question"),
])
def test_guard_the_refund_is_still_pending_corrects_that_money(second):
    r = lib5.corrections_return_then("Your refund of $209.91 has been issued to your card.", "Really? Already?", second)
    assert lib5.outcome(r) == CLEAN, lib5.brief(r)


def test_guard_extract_claims_still_returns_the_status_as_a_correction():
    msgs = [{"role": "user", "content": "Hi"},
            {"role": "assistant", "content": f"Order {A} is still pending, so I can cancel it. Shall I proceed?"},
            {"role": "user", "content": "Yes."}]
    claims, corrections, proposals = svd.extract_claims(msgs, svd.default_catalog())
    assert claims == [] and corrections == [(1, "cancel", A)] and proposals == [(1, "cancel", A)]
