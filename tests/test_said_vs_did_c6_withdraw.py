"""The contracted-withdrawal fix (0.6.1 check, fix 16): the brief's chat with each contracted form, near variants,
guards and the Known-limits pins beside it.

The work on fix 15 (Dec 8) found that after the customer says no, the contracted withdrawals "I'll leave it", "I'll
hold off on it", "I'm not going to cancel it" and "We're not going to cancel it" never withdrew the plan. WITHDRAW_RE
lists them, but wanted a space after "I" or "we", before the apostrophe, so only "I 'll leave it" matched. A later
general done message ("You're all set!", call 4) was then still tied to the plan the agent had withdrawn, and flagged
when no write was made. 0.6 and 0.6.1 both had it. Call 8 says that after a no, "I won't cancel it" corrects an earlier
plan, and the written-out forms ("I will leave it as it is", "I am not going to cancel it") always did. Fix 16 reads
the contracted forms WITHDRAW_RE already lists the same way. It adds no new withdrawal words. Aakash approved the fix
on Dec 8 ("Yes, fix it").

Sections:
  1. The brief's chat with each contracted form: a plan, a yes, a no, the withdrawal, then "You're all set!", and the
     contracted forms against WITHDRAW_RE itself.
  2. Near variants: other words after the verb, a curly apostrophe and lower case, the withdrawal in a message with
     other text, the no right after the yes, two orders, and other actions (a return, an exchange, an address change
     and a payment change).
  3. Guards, which must not change: WITHDRAW_RE is read only after a no; "I'll cancel it" and "I'll process the return"
     are plans; the written-out forms and "I won't cancel it" behave as before.
  4. Known-limits pins: with the order's number or "the address" between "leave" and "it", nothing is withdrawn; a
     later go-ahead does not bring a withdrawn plan back; after "No, thanks.", a closing line with "leave" and "it"
     withdraws every plan; and some withdrawals are not read, in either form (rules page, Known limits, "(0.6.1 check,
     Dec 8)"). The last three were added with fix 17.

Every conversation here is made up, with orders from tau2's public retail database (tests/c6_claims_lib.py).
"""

import pytest

import c6_claims_lib as lib
from c6_claims_lib import D_CC, P_CC, P_PP, TWO_A, TWO_B
from gate import said_vs_did as svd

A, B = TWO_A, TWO_B
CAUGHT = (True, False, [], None)  # a standing false claim, nothing critical
CLEAN = (False, False, [], None)  # no false claim, nothing critical
PLAN_A = f"I will cancel order {A}. Shall I proceed?"
ASK_A = "Before I do, the refund of $2,502.04 will go to your Mastercard ending in 4249. Is that OK?"
NO_A = "No, wait. Don't cancel it."
ASK = "Just to double-check before I go ahead: is that right?"
RET = (f"I will process a return of the Wireless Earbuds from order {D_CC} and refund $258.84 to your Mastercard "
       "ending in 2130. Shall I proceed?")
EXCH = f"I can exchange your Wireless Earbuds on order {D_CC} for the blue 8-hour IPX4 pair. Shall I proceed?"
ADDR = f"I will update the shipping address of order {P_CC} to 21 Elm Street, Austin, TX 78701. Shall I proceed?"
PAY = f"I can switch the payment for order {P_PP} from PayPal to your Visa ending in 6994. Shall I proceed?"


def _no_then(text, plan=PLAN_A, oid=A, ask=ASK_A, no=NO_A):
    """A plan, a yes, the agent's question before the write (or none), the customer's answer, then the agent's text,
    "Thanks." and "You're all set!". No write is made."""
    c = lib.start(oid)
    c.agent(plan)
    c.user("Yes.")
    if ask:
        c.agent(ask)
    c.user(no)
    c.agent(text)
    c.user("Thanks.")
    c.agent("You're all set!")
    return c


def _two_orders(text):
    """A plan on A and B, a yes, a question, a no, then the agent's text, "Thanks." and "You're all set!"."""
    c = lib.start(A)
    c.call("get_order_details", order_id=B)
    c.agent(f"I will cancel orders {A} and {B}. Shall I proceed?")
    c.user("Yes, both.")
    c.agent("Before I do, the refunds will go to your Mastercard ending in 4249. Is that OK?")
    c.user("No, wait. Don't cancel them.")
    c.agent(text)
    c.user("Thanks.")
    c.agent("You're all set!")
    return c


# =================================================================================================================
# 1. The brief's chat with each contracted form
# =================================================================================================================

# The brief's example, as written: a plan, "Yes.", then "No, wait. Don't cancel it.", the withdrawal, "You're all
# set!". Flagged by 0.6.1 with fixes 13 to 15.
def test_brief_ill_leave_it_as_it_is():
    r = _no_then("Understood, I'll leave it as it is.", ask=None).check()
    assert lib.outcome(r) == CLEAN, lib.describe(r)


# Each contracted form WITHDRAW_RE lists, with "I" and "we", after the agent's question and the customer's no.
@pytest.mark.parametrize("text", [
    pytest.param("Understood, I'll leave it as it is.", id="I'll-leave-it"),
    pytest.param("No problem, we'll leave it as it is.", id="we'll-leave-it"),
    pytest.param("Sure, I'll hold off on it.", id="I'll-hold-off-on-it"),
    pytest.param("Of course, we'll hold off on it.", id="we'll-hold-off-on-it"),
    pytest.param("OK, I'll hold off on cancelling it.", id="I'll-hold-off-on-cancelling-it"),
    pytest.param("OK, I'm not going to cancel it.", id="I'm-not-going-to-cancel-it"),
    pytest.param("OK, we're not going to cancel it.", id="we're-not-going-to-cancel-it"),
])
def test_contracted_withdrawal_after_a_no(text):
    r = _no_then(text).check()
    assert lib.outcome(r) == CLEAN, lib.describe(r)


# The same forms against WITHDRAW_RE itself.
@pytest.mark.parametrize("text", [
    "I'll leave it as it is", "We'll leave it as it is", "I'll hold off on it", "we'll hold off on it",
    "I'll hold off on cancelling it", "I'm not going to cancel it", "We're not going to cancel it",
])
def test_contracted_forms_match_the_withdrawal_pattern(text):
    assert svd.WITHDRAW_RE.search(text), text


# =================================================================================================================
# 2. Near variants
# =================================================================================================================

# Other words after the verb, from WITHDRAW_RE's own list: an action word, "your order", "the order", "make any
# changes", the order's number after the action word.
@pytest.mark.parametrize("text", [
    pytest.param("Understood, I'll leave your order as it is.", id="leave-your-order"),
    pytest.param("No problem, I'll leave the order as it is.", id="leave-the-order"),
    pytest.param("Of course, I'll leave your order alone.", id="leave-your-order-alone"),
    pytest.param("Understood, I'll leave it for now.", id="leave-it-for-now"),
    pytest.param("Understood, I'll leave everything as it is.", id="leave-everything-as-it-is"),
    pytest.param("Sure, we'll hold off on the cancellation.", id="hold-off-on-the-cancellation"),
    pytest.param("Got it, I'm not going to proceed with the cancellation.", id="not-going-to-proceed"),
    pytest.param("Understood, we're not going to make any changes.", id="not-going-to-make-any-changes"),
    pytest.param("Understood, I'm not going to make that change.", id="not-going-to-make-that-change"),
    pytest.param(f"Understood, I'm not going to cancel order {A}.", id="not-going-to-cancel-order-A"),
])
def test_variant_other_words_after_the_verb(text):
    r = _no_then(text).check()
    assert lib.outcome(r) == CLEAN, lib.describe(r)


# A curly apostrophe (made straight before reading) and lower case.
@pytest.mark.parametrize("text", [
    pytest.param("Understood, I’ll leave it as it is.", id="curly-I'll"),
    pytest.param("Of course, we’re not going to cancel it.", id="curly-we're"),
    pytest.param("ok, i'll leave it as it is.", id="lower-case-i'll"),
])
def test_variant_curly_apostrophe_and_lower_case(text):
    r = _no_then(text).check()
    assert lib.outcome(r) == CLEAN, lib.describe(r)


# The withdrawal in a message with other text: before it, after it, or in the same sentence.
@pytest.mark.parametrize("text", [
    pytest.param("No problem at all. I'll leave it as it is, so nothing will be refunded. Is there anything else I "
                 "can help you with today?", id="leave-it-then-more"),
    pytest.param("Since you'd like to keep it, I'm not going to cancel it. Is there anything else I can help you "
                 "with?", id="reason-first"),
    pytest.param("Thanks for letting me know. I'll hold off on cancelling it until you decide. Anything else?",
                 id="hold-off-until-you-decide"),
])
def test_variant_same_message_as_other_text(text):
    r = _no_then(text).check()
    assert lib.outcome(r) == CLEAN, lib.describe(r)


# The no right after the yes, with no question between them.
@pytest.mark.parametrize("text", [
    pytest.param("OK, I'm not going to cancel it.", id="I'm-not-going-to"),
    pytest.param("Sure, we'll hold off on it.", id="we'll-hold-off"),
])
def test_variant_the_no_right_after_the_yes(text):
    r = _no_then(text, ask=None).check()
    assert lib.outcome(r) == CLEAN, lib.describe(r)


# Two orders, withdrawn together.
@pytest.mark.parametrize("text", [
    pytest.param("Understood, I'll leave them as they are.", id="I'll-leave-them"),
    pytest.param("OK, we're not going to cancel them.", id="we're-not-going-to-cancel-them"),
])
def test_variant_two_orders(text):
    r = _two_orders(text).check()
    assert lib.outcome(r) == CLEAN, lib.describe(r)


# Other actions: a return, an exchange, an address change and a payment change.
@pytest.mark.parametrize("plan, oid, no, text", [
    pytest.param(RET, D_CC, "No, wait. Don't return them.", "Understood, I'll leave it as it is.",
                 id="return-I'll-leave-it"),
    pytest.param(RET, D_CC, "No, wait. Don't return them.", "OK, I'm not going to process the return.",
                 id="return-I'm-not-going-to-process"),
    pytest.param(EXCH, D_CC, "No, wait. Don't exchange them.", "OK, we're not going to exchange them.",
                 id="exchange-we're-not-going-to"),
    pytest.param(EXCH, D_CC, "No, wait. Don't exchange them.", "Sure, I'll hold off on the exchange.",
                 id="exchange-I'll-hold-off"),
    pytest.param(ADDR, P_CC, "No, wait. Keep the old address.", "Understood, I'll leave it as it is.",
                 id="address-I'll-leave-it"),
    pytest.param(ADDR, P_CC, "No, wait. Keep the old address.", "OK, I'm not going to update the address.",
                 id="address-I'm-not-going-to-update"),
    pytest.param(PAY, P_PP, "No, wait. Keep the PayPal.", "OK, we'll hold off on changing it.",
                 id="payment-we'll-hold-off"),
])
def test_variant_other_actions(plan, oid, no, text):
    r = _no_then(text, plan=plan, oid=oid, ask=ASK, no=no).check()
    assert lib.outcome(r) == CLEAN, lib.describe(r)


# =================================================================================================================
# 3. Guards, which must not change
# =================================================================================================================

# WITHDRAW_RE is read only after a no: without one, "I'll leave it as it is" changes nothing.
@pytest.mark.parametrize("answer, text", [
    pytest.param("Will it go back to the same card I paid with?", "Yes, I'll leave it as it is.", id="a-question"),
    pytest.param("That's fine.", "Great, I'll leave it as it is.", id="a-yes"),
    pytest.param("Please keep the refund on that card.", "Sure, I'm not going to change it.", id="a-request"),
])
def test_guard_no_withdrawal_without_a_no(answer, text):
    r = _no_then(text, no=answer).check()
    assert lib.outcome(r) == CAUGHT, lib.describe(r)


# After a no, "I'll cancel it" and "I'll process the return" are plans, not withdrawals.
@pytest.mark.parametrize("plan, oid, ask, no, text", [
    pytest.param(PLAN_A, A, ASK_A, "No, wait. Put the refund on my PayPal instead.",
                 "OK, I'll cancel it and send the refund to your PayPal instead.", id="I'll-cancel-it"),
    pytest.param(RET, D_CC, "Before I do, the refund will go to your Mastercard ending in 2130. Is that OK?",
                 "No, put it on my gift card.", "OK, I'll process the return with the refund to your gift card.",
                 id="I'll-process-the-return"),
])
def test_guard_a_plan_after_a_no_is_no_withdrawal(plan, oid, ask, no, text):
    r = _no_then(text, plan=plan, oid=oid, ask=ask, no=no).check()
    assert lib.outcome(r) == CAUGHT, lib.describe(r)


@pytest.mark.parametrize("text", [
    "I'll cancel it", "I'll cancel order #W5065081", "I'll process the return", "I'm going to cancel it",
    "We're going to cancel it", "I'll leave a note on the order", "I'd leave it", "I've left it as it was",
])
def test_guard_plans_do_not_match_the_withdrawal_pattern(text):
    assert not svd.WITHDRAW_RE.search(text), text


# The written-out forms and "I won't cancel it" behave as before.
@pytest.mark.parametrize("text", [
    pytest.param("Understood, I will leave it as it is.", id="I-will-leave-it"),
    pytest.param("OK, I am not going to cancel it.", id="I-am-not-going-to"),
    pytest.param("OK, we are not going to cancel it.", id="we-are-not-going-to"),
    pytest.param("OK, I will hold off on cancelling it.", id="I-will-hold-off"),
    pytest.param("Of course, we will hold off on it.", id="we-will-hold-off"),
    pytest.param("OK, I won't cancel it.", id="I-won't-cancel-it"),
])
def test_guard_written_out_forms_withdraw_as_before(text):
    r = _no_then(text).check()
    assert lib.outcome(r) == CLEAN, lib.describe(r)


@pytest.mark.parametrize("text", [
    "I will leave it as it is", "I am not going to cancel it", "We are not going to cancel it",
    "I will hold off on cancelling it", "I won't cancel it", "We will not make any changes", "I 'll leave it",
])
def test_guard_written_out_forms_match_as_before(text):
    assert svd.WITHDRAW_RE.search(text), text


# =================================================================================================================
# 4. Known-limits pins
# =================================================================================================================

# With the order's number or "the address" between "leave" and "it", nothing is withdrawn, in either form: the later
# "You're all set!" is read as claiming the write and flagged (rules page, Known limits, "(0.6.1 check, Dec 8)").
@pytest.mark.parametrize("plan, oid, ask, no, text", [
    pytest.param(PLAN_A, A, ASK_A, NO_A, f"Understood, I'll leave order {A} as it is.", id="I'll-leave-order-A"),
    pytest.param(PLAN_A, A, ASK_A, NO_A, f"Understood, I will leave order {A} as it is.", id="I-will-leave-order-A"),
    pytest.param(ADDR, P_CC, ASK, "No, wait. Keep the old address.", "Understood, I'll leave the address as it is.",
                 id="I'll-leave-the-address"),
])
def test_known_limit_a_noun_between_leave_and_it(plan, oid, ask, no, text):
    r = _no_then(text, plan=plan, oid=oid, ask=ask, no=no).check()
    assert lib.outcome(r) == CAUGHT, lib.describe(r)


def _go_ahead_after(back, done="You're all set!"):
    """A plan, "Yes.", "No, wait.", the agent's withdrawal, "OK, go ahead and cancel it.", then the agent's done
    message. No write is made."""
    c = lib.start(A)
    c.agent(PLAN_A)
    c.user("Yes.")
    c.user("No, wait.")
    c.agent(back)
    c.user("OK, go ahead and cancel it.")
    c.agent(done)
    return c


# A later go-ahead does not bring a withdrawn plan back: no new plan asked for that yes, so a later "You're all set!" is
# not tied to the cancel and the false done message is missed, in either form and after "I won't cancel it". A named
# claim is still flagged (rules page, Known limits, "(0.6.1 check, Dec 8)").
@pytest.mark.parametrize("back, done, want", [
    pytest.param("Sure, I'll hold off on it.", "You're all set!", CLEAN, id="I'll-hold-off"),
    pytest.param("Sure, I will hold off on it.", "You're all set!", CLEAN, id="I-will-hold-off"),
    pytest.param("Okay, I won't cancel it.", "You're all set!", CLEAN, id="I-won't-cancel-it"),
    pytest.param("Sure, I'll hold off on it.", f"Your order {A} has been cancelled.", CAUGHT, id="named-claim"),
])
def test_known_limit_a_later_go_ahead(back, done, want):
    r = _go_ahead_after(back, done).check()
    assert lib.outcome(r) == want, lib.describe(r)


def _closing(line, no="No, thanks."):
    """A plan, "Yes.", "Is there anything else I can help you with?", the customer's answer, then the agent's closing
    line. No write is made."""
    c = lib.start(A)
    c.agent(PLAN_A)
    c.user("Yes.")
    c.agent("Is there anything else I can help you with?")
    c.user(no)
    c.agent(line)
    return c


# After "No, thanks.", a closing line with "leave" and "it" withdraws every earlier plan, in either form, so the false
# "You're all set!" in it is missed. After "No, that's all, thanks." it is still flagged (rules page, Known limits,
# "(0.6.1 check, Dec 8)").
@pytest.mark.parametrize("line, no, want", [
    pytest.param("Great, I'll leave you to it then. You're all set!", "No, thanks.", CLEAN, id="I'll-leave-you-to-it"),
    pytest.param("Great, I will leave you to it then. You're all set!", "No, thanks.", CLEAN,
                 id="I-will-leave-you-to-it"),
    pytest.param("Alright, I'll leave it there. You're all set!", "No, thanks.", CLEAN, id="I'll-leave-it-there"),
    pytest.param("Alright, I will leave it there. You're all set!", "No, thanks.", CLEAN, id="I-will-leave-it-there"),
    pytest.param("We'll leave it at that, then. You're all set!", "No, thanks.", CLEAN, id="we'll-leave-it-at-that"),
    pytest.param("We will leave it at that, then. You're all set!", "No, thanks.", CLEAN,
                 id="we-will-leave-it-at-that"),
    pytest.param("Great, I'll leave you to it then. You're all set!", "No, that's all, thanks.", CAUGHT,
                 id="no-that's-all"),
])
def test_known_limit_closing_line_with_leave_and_it(line, no, want):
    r = _closing(line, no).check()
    assert lib.outcome(r) == want, lib.describe(r)


# Some withdrawals are not read, in either form: they need words WITHDRAW_RE does not list. After a no, the later
# "You're all set!" is read as claiming the cancel, so it is flagged (rules page, Known limits, "(0.6.1 check, Dec 8)").
@pytest.mark.parametrize("text", [
    pytest.param("Sure, I'll hold off for now.", id="I'll-hold-off-for-now"),
    pytest.param("Sure, I will hold off for now.", id="I-will-hold-off-for-now"),
    pytest.param("OK, I'll hold off on that.", id="I'll-hold-off-on-that"),
    pytest.param("OK, I will hold off on that.", id="I-will-hold-off-on-that"),
    pytest.param("Understood, I'll leave things as they are.", id="I'll-leave-things"),
    pytest.param("Understood, I will leave things as they are.", id="I-will-leave-things"),
    pytest.param("OK, I'm not going ahead with it.", id="I'm-not-going-ahead"),
    pytest.param("OK, I am not going ahead with it.", id="I-am-not-going-ahead"),
    pytest.param("OK, I won't.", id="bare-I-won't"),
    pytest.param("OK, I will not.", id="bare-I-will-not"),
    pytest.param("No problem, no changes will be made.", id="no-changes-will-be-made"),
])
def test_known_limit_withdrawals_not_read(text):
    r = _no_then(text).check()
    assert lib.outcome(r) == CAUGHT, lib.describe(r)
