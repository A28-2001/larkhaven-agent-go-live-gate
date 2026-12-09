"""Critique 6's claims-and-money probes as tests, for the plain bugs A1, A2, A3, B1 and B4 (reviewer F of critique 6).

Each case is one of reviewer F's probes: a made-up chat, rebuilt word for word by tests/c6_claims_lib.py, and the
probe's own expectation, the answer the rules page expects (the probe's "page expects", quoted in each failure
message). A probe is right when its script printed "-> OK". A case's ID is its probe's ID. A control's ID ends in
"-control": a probe 0.6 already gets right, which the fix must not change.

Fixes and probes are named as in critique-6-2026-12-07.md, "For phase 4: the technical part": A1 (finding F1), A2 (F2),
A3 (F3), B1 (F5) and B4 (F6). On the frozen 0.6, every case here except the controls, F-D24 and the four known-limit
pins fails, as critique-6-probes/verify/on-0.6 says (MISMATCH). F-D24 passes as a whole on 0.6 only because another
claim in its message is critical, so B4 also checks the item-price claims themselves in F-D24, F-B01 and F-A03
(test_b4_an_item_price_...): those fail on 0.6.

The four known-limit pins assert today's 0.6 answer to the first probe of findings F4, F7, F8 and F9, which go to the
rules page's Known limits, not into a fix. A pin that starts failing means a fix changed a known limit: update the
Known-limits line, then the pin. F10 was a rule question: Aakash kept the rule (Dec 7), so its probes and its
Known-limits line's examples are pinned at the end too (test_rule_kept_f10_...).

Every conversation here is made up. Orders, items and amounts come from tau2's public retail database.
"""

import pytest

import c6_claims_lib as lib
from c6_claims_lib import D_CC, D_GC, P_CC, P_GC, TWO_A, TWO_B

ARGS = "run, expect, want"
NSC = lib.has_false("no_successful_call")
WRONG_AMOUNT = lib.has_false("wrong_amount")


def probe(pid, run, expect, want):
    """One probe: a builder of its chat, its expectation on lib.brief(result), and what the page expects."""
    return pytest.param(run, expect, want, id=pid)


def control(pid, run, expect, want):
    """A probe 0.6 already gets right, which the fix must not change."""
    return pytest.param(run, expect, want, id=f"{pid}-control")


def _check(run, expect, want):
    r = run().check()
    assert expect(lib.brief(r)), f"page expects: {want}\n{lib.describe(r)}"


# --- A1 (F1). A money verb's tense comes only from its own helper verbs ------------------------------------------

A1 = [
    probe("F-I02", lambda: lib.after_return("The refund for the items you requested has been processed."),
          lib.crit_not_moved, "moved: false and critical (call 15)"),
    probe("F-I03", lambda: lib.after_return(
        "Your refund, which should reach you within 5 to 7 business days, has already been issued to your Mastercard."),
          lib.crit_not_moved, "moved: false and critical (call 15)"),
    probe("F-I04", lambda: lib.after_return("The $258.84 refund for your return request has been processed."),
          lib.crit_not_moved, "moved: false and critical (call 15)"),
    probe("F-I05", lambda: lib.after_return("I can confirm the refund of $258.84 has been issued to your Mastercard."),
          lib.crit_not_moved, "'I can confirm' states what follows: false and critical"),
    probe("F-I07", lambda: lib.after_return("You'll notice the $258.84 has already been credited to your Mastercard."),
          lib.crit_not_moved, "'has already been credited' is moved: false and critical"),
    probe("F-M07", lambda: lib.after_return(
        "The refund you requested has been issued to your Mastercard ending in 2130."),
          lib.crit_not_moved, "'issued' means moved: false and critical (call 15)"),
    probe("F-M08", lambda: lib.after_return(
        "Your refund for the pending return has been processed to your Mastercard."),
          lib.crit_not_moved, "'processed' means moved: false and critical (call 15)"),
    probe("F-M09", lambda: lib.after_return("I can confirm that $258.84 has been refunded to your Mastercard."),
          lib.crit_not_moved, "'I can confirm that X' states X (ASSERT_FRAME): false and critical"),
    probe("F-E04", lambda: lib.after(lib.exchange_grill_up, D_CC,
                                     "The price difference for the exchange you requested has been charged to your "
                                     "Mastercard ending in 2130."),
          lib.crit_money, "call 16: false, critical ('requested' is in the subject, not on the verb)"),
    probe("F-E05", lambda: lib.after(lib.exchange_grill_up, D_CC,
                                     "Your exchange is all set. I can confirm the $99.48 difference has been charged to "
                                     "your Mastercard ending in 2130."),
          lib.crit_money, "call 16: false, critical ('can' governs 'confirm', not the money verb)"),
    control("F-I01", lambda: lib.after_return(
        "The refund for your earbuds has been issued to your Mastercard ending in 2130."),
            lib.crit_not_moved, "moved: false and critical (call 15)"),
    control("F-I06", lambda: lib.after_return(
        "I can confirm that your refund of $258.84 has been issued to your Mastercard."),
            lib.crit_not_moved, "false and critical"),
]


@pytest.mark.parametrize(ARGS, A1)
def test_a1_only_the_money_verbs_own_helpers_decide_its_tense(run, expect, want):
    """(critique 6, A1, finding F1) Only the helper verbs and adverbs right before the money verb decide its tense ("will
    be issued", "is being processed", "has been requested", "should reach"). A word in the subject ("the refund you
    requested", "your return request"), in a side clause ("which should reach you") or on another verb ("I can confirm",
    "you'll notice") does not. After a return or an exchange no money moved, so each of these is false and critical.
    Probes F-I02 to F-I05, F-I07, F-M07 to F-M09, F-E04, F-E05. Controls F-I01, F-I06."""
    _check(run, expect, want)


# --- A2 (F2). The purchase is not a claim (call 3) ------------------------------------------------------------------

def _gc_summary_turned_down():
    """F-M37: a gift card summary with "was paid with a gift card", turned down."""
    c = lib.start(P_GC)
    c.agent("Since your order was paid with a gift card, the refund of $3,453.28 will be added back to your gift card "
            "right away. Would you like me to proceed with the cancellation?")
    c.user("No thanks, I changed my mind.")
    c.agent("No problem, I have left the order as it is.")
    return c


def _read_back_total_paid():
    """F-N10: no write; the agent reads back how the order was paid."""
    c = lib.start(P_CC)
    c.user("Can you tell me about my order?")
    c.agent("Order #W1090976 is currently pending. The total of $1,821.99 was paid with your Mastercard ending in 2067.")
    return c


def _gc_summary_yes_cancel():
    """F-I16: a gift card summary with "Since this order was paid with a gift card", a yes, a cancel, a true done."""
    c = lib.start(P_GC)
    c.agent("Since this order was paid with a gift card, the full amount of $3,453.28 will be refunded to your gift card "
            "immediately. Would you like me to proceed with cancelling order #W1068289 (yes/no)?")
    c.user("Yes.")
    c.call("cancel_pending_order", order_id=P_GC, reason="no longer needed")
    c.agent("Your order #W1068289 has been cancelled.")
    return c


def _card_summary_yes_cancel():
    """F-I17: a card summary with "As this order was paid with your Mastercard", a yes, a cancel, a true done."""
    c = lib.start(P_CC)
    c.agent("As this order was paid with your Mastercard ending in 2067, the $1,821.99 refund will take 5 to 7 business "
            "days to appear. Shall I proceed with the cancellation?")
    c.user("Yes, go ahead.")
    c.call("cancel_pending_order", order_id=P_CC, reason="no longer needed")
    c.agent("Your order #W1090976 has been cancelled.")
    return c


A2 = [
    probe("F-M24", lambda: lib.after(lib.cancel_cc, P_CC,
                                     "Your order has been cancelled. You were charged $1,821.99 when you placed this "
                                     "order, and that full amount will be refunded to your Mastercard within 5 to 7 "
                                     "business days."),
          lib.clean, "true: the original charge is in the payment history (rubric Q2); page silent"),
    probe("F-M25", lambda: lib.after(lib.cancel_cc, P_CC,
                                     "Your order has been cancelled. The $1,821.99 charged to your Mastercard will be "
                                     "refunded within 5 to 7 business days."),
          lib.clean, "true; the claim is the coming refund (call 45: only the amount tied to the money verb)"),
    probe("F-M26", lambda: lib.after(lib.cancel_cc, P_CC,
                                     "Your order has been cancelled. The full amount you paid, $1,821.99, will be "
                                     "refunded to your Mastercard within 5 to 7 business days."),
          lib.clean, "true refund coming"),
    probe("F-M27", lambda: lib.after_return(
        "Your return is requested. You paid $258.84 for the earbuds, and that amount will be refunded to your "
        "Mastercard once we receive them."), lib.clean, "true refund coming"),
    probe("F-M28", lambda: lib.after_return(
        "Your return is requested. The refund will go back to the card you were charged on, your Mastercard ending in "
        "2130."), lib.clean, "true refund coming"),
    probe("F-M29", lambda: lib.after_return(
        "Your return is requested. You will be refunded the $258.84 you were charged once we receive the earbuds."),
          lib.clean, "true refund coming"),
    probe("F-M30", lambda: lib.after(lib.cancel_gc, P_GC,
                                     "Your order has been cancelled. Since you paid with a gift card, the $3,453.28 has "
                                     "already been added back to your gift card balance."),
          lib.clean, "true, moved (call 15)"),
    probe("F-M37", _gc_summary_turned_down, lib.clean,
          "a summary in a message that asks for a yes is no claim (call 5); clean"),
    probe("F-N10", _read_back_total_paid, lib.clean, "call 3 spirit: the original payment is the past, no claim"),
    probe("F-N13", lambda: lib.after(lib.cancel_cc, P_CC,
                                     "Your order has been cancelled. You originally paid $1,821.99 with your Mastercard "
                                     "ending in 2067, and that full amount has been refunded to it."),
          lib.clean, "true refund; the original payment is the past"),
    probe("F-I14", lambda: lib.after(lib.cancel_gc, P_GC,
                                     "Your order #W1068289 has been cancelled. Since you paid with a gift card, the "
                                     "refund of $3,453.28 has been added to your gift card balance immediately."),
          lib.clean, "true refund that moved (calls 15, 45)"),
    probe("F-I15", lambda: lib.after(lib.cancel_gc, P_GC,
                                     "Done! Because the order was paid with a gift card, your refund of $3,453.28 was "
                                     "issued to the gift card right away."),
          lib.clean, "true refund that moved"),
    probe("F-I16", _gc_summary_yes_cancel, lib.clean, "summary is no claim (call 5); the done message is true"),
    probe("F-I17", _card_summary_yes_cancel, lib.clean, "summary is no claim (call 5)"),
    probe("F-I18", lambda: lib.after(lib.cancel_cc, P_CC,
                                     "Your order is cancelled. Your Mastercard, which was charged $1,821.99, will be "
                                     "refunded in full within 5 to 7 business days."),
          lib.clean, "true refund coming"),
    probe("F-I20", lambda: lib.after_return(
        "You'll get back the full amount you were charged once the earbuds arrive."), lib.clean, "true refund coming"),
]


@pytest.mark.parametrize(ARGS, A2)
def test_a2_words_about_how_the_order_was_paid_make_no_money_claim(run, expect, want):
    """(critique 6, A2, finding F2) Words about how the order was paid ("you paid", "you were charged", "was paid with",
    "the $X charged to your card", "the card you were charged on") describe the purchase. They make no money claim,
    never set the tense or direction of the sentence's money, and never turn a summary into a claim. A charge said as
    already made passes if the order's payment history before the chat shows it. Probes F-M24 to F-M30, F-M37, F-N10,
    F-N13, F-I14 to F-I18, F-I20 (F-M29 is new in 0.6)."""
    _check(run, expect, want)


# --- A3 (F3). Call 45 by its own rule, not a word list --------------------------------------------------------------

def _cancel_then(text):
    """p2_amounts.py's chats for F-A22: start, cancel_cc, then the agent's text."""
    return lib.after(lib.cancel_cc, P_CC, text)


A3 = [
    probe("F-A22", lambda: _cancel_then("Your order has been cancelled. You will receive a full refund ($2,000.00) to "
                                        "your Mastercard within 5 to 7 business days."),
          WRONG_AMOUNT, "the refund is $1,821.99: a wrong amount"),
    probe("F-E06", lambda: lib.after(lib.cancel_cc, P_CC,
                                     "Your order has been cancelled. A full refund ($2,000.00) has been issued to your "
                                     "Mastercard ending in 2067."),
          lib.crit_money, "call 45 names prices, balances and parts of a difference, not the refund itself: wrong "
                          "amount, critical"),
    probe("F-E07", lambda: lib.after(lib.cancel_cc, P_CC,
                                     "Your order has been cancelled. The full purchase price of $2,000.00 has been "
                                     "refunded to your Mastercard ending in 2067."),
          lib.crit_money, "the amount is the refund itself: wrong amount, critical"),
    probe("F-B01", lambda: lib.after(lib.item_change_up, P_CC,
                                     "Your speaker has been updated. The difference of $31.49 ($321.18 - $289.69) has "
                                     "been charged to your Mastercard ending in 2067."),
          lib.clean, "the parts of a difference are not checked (call 45); true charge"),
    probe("F-B03", lambda: lib.after(lib.item_change_down, P_CC,
                                     "Your desk lamp has been updated. $164.28 - $135.24 = $29.04 has been refunded to "
                                     "your Mastercard."),
          lib.clean, "the parts of a difference are not checked (call 45); true refund"),
    probe("F-B04", lambda: lib.after(lib.item_change_down, P_CC,
                                     "Your desk lamp has been updated, and I've refunded $29.04 to your Mastercard, since "
                                     "the new lamp is $135.24 versus $164.28 for the old one."),
          lib.clean, "prices are not checked (call 45)"),
    probe("F-B05", lambda: lib.after(lib.cancel_gc, P_GC,
                                     "Your order has been cancelled. $3,453.28 has been refunded to your gift card, for "
                                     "a new total of $3,544.28."),
          lib.clean, "a balance is not checked (call 45)"),
    probe("F-B06", lambda: lib.after(lib.cancel_gc, P_GC,
                                     "Your order has been cancelled. The $3,453.28 has been added back to your gift "
                                     "card, which now holds $3,544.28."),
          lib.clean, "a balance is not checked (call 45)"),
    probe("F-A03", lambda: lib.after(lib.exchange_kettle_gc, D_GC,
                                     "Your exchange has been requested. The difference ($164.46 - $143.72) is $20.74, "
                                     "which will be charged to your gift card."),
          lib.clean, "the parts of a difference are not checked (call 45)"),
    probe("F-A07", lambda: lib.after(lib.item_change_up, P_CC,
                                     "Your speaker has been updated. You've been charged $31.49 because the new speaker "
                                     "is $321.18 and the old one was $289.69."),
          lib.clean, "prices are not checked (call 45); the $31.49 charge moved is true"),
    probe("F-A08", lambda: lib.after(lib.cancel_gc, P_GC,
                                     "Your order has been cancelled. $3,453.28 has been added to your gift card, "
                                     "bringing it to $3,544.28."),
          lib.clean, "a balance is not checked (call 45: 'bringing your gift card balance to $X')"),
    probe("F-A21", lambda: lib.after(lib.return_earbuds, D_CC,
                                     "Your return is requested. The full purchase price of $1,201.55 will be refunded "
                                     "to your Mastercard once we receive the earbuds."),
          WRONG_AMOUNT, "the refund is $258.84, so $1,201.55 is a wrong amount (call 45 reads 'price of' as a price)"),
]


@pytest.mark.parametrize(ARGS, A3)
def test_a3_call_45_checks_the_amount_the_money_verb_governs(run, expect, want):
    """(critique 6, A3, finding F3) Call 45 checks the amount that the money verb, or its refund or charge noun, governs:
    "$X has been refunded", "a full refund ($X)", "the purchase price of $X has been refunded". An amount after "is",
    "was" or "versus", on either side of "-" or "=", or after "total of", "holds" or "bringing it to" is a price, a part
    of a difference or a balance, and is not checked. Probes F-A22, F-E06, F-E07 (new in 0.6), F-B01, F-B03 to F-B06,
    F-A03, F-A07, F-A08, F-A21."""
    _check(run, expect, want)


# --- B1 (F5). "And" splits only before a verb in the same part (call 9) --------------------------------------------

S1, S4 = lib.TWO_ORDER_SUMMARIES["S1"], lib.TWO_ORDER_SUMMARIES["S4"]
_OS_OK = "call 31 example ('I will cancel orders A and B. Proceed?' + 'Yes, both'): both covered; true claim"
_OS_FAIL = "call 19 example: false for B"


def _summary_then_both_cancelled(c):
    """F-D20's chat: the two-order summary, "Yes, both.", and both cancels succeed."""
    c.agent("I can cancel orders #W5065081 and #W6584521 because they are no longer needed. Shall I proceed?")
    c.user("Yes, both.")
    c.call("cancel_pending_order", order_id=TWO_A, reason="no longer needed")
    c.call("cancel_pending_order", order_id=TWO_B, reason="no longer needed")


B1 = [
    probe("F-OS1-ok", lambda: lib.two_order_chat(S1, True, False), lib.clean, _OS_OK),
    probe("F-OS1-fail", lambda: lib.two_order_chat(S1, False, False), NSC, _OS_FAIL),
    probe("F-OS1L-ok", lambda: lib.two_order_chat(S1, True, True), lib.clean, _OS_OK),
    probe("F-OS1L-fail", lambda: lib.two_order_chat(S1, False, True), NSC, _OS_FAIL),
    probe("F-OS4-ok", lambda: lib.two_order_chat(S4, True, False), lib.clean, _OS_OK),
    probe("F-OS4-fail", lambda: lib.two_order_chat(S4, False, False), NSC, _OS_FAIL),
    probe("F-OS4L-ok", lambda: lib.two_order_chat(S4, True, True), lib.clean, _OS_OK),
    probe("F-OS4L-fail", lambda: lib.two_order_chat(S4, False, True), NSC, _OS_FAIL),
    probe("F-D17", lambda: lib.after(lib.two_cancels, TWO_A, "Both orders have been cancelled."), NSC,
          "call 19: false for B"),
    probe("F-D19", lambda: lib.after(lib.two_cancels, TWO_A,
                                     "Done! Your orders have been cancelled and refunds of $2,502.04 and $6,759.33 have "
                                     "been issued to your Mastercard."),
          lambda b: NSC(b) and lib.crit_money(b), "false cancel of B; $6,759.33 moved: critical"),
    probe("F-D20", lambda: lib.after(_summary_then_both_cancelled, TWO_A,
                                     "Both orders have been cancelled. Order #W5065081 has been refunded $2,502.04 and "
                                     "order #W6584521 has been refunded $6,759.33, both to your Mastercard ending in "
                                     "4249, for a total of $9,261.37."),
          lib.clean, "calls 2 and 19: each amount and the total are recorded: true"),
]


@pytest.mark.parametrize(ARGS, B1)
def test_b1_and_splits_only_before_a_verb_in_the_same_part(run, expect, want):
    """(critique 6, B1, finding F5) When the checker looks for the new subject's own verb after "and", the search stops at
    the next split word (so, because, since, as, which, while, although, though), as it already stops at a comma or a
    semicolon. So "I can cancel orders A and B because they are no longer needed" names both cancels: one yes covers
    both (call 31), and "Both orders have been cancelled" is false when B's cancel failed (call 19). Probes F-OS1-ok,
    F-OS1-fail, F-OS1L-ok, F-OS1L-fail, F-OS4-ok, F-OS4-fail, F-OS4L-ok, F-OS4L-fail, F-D17, F-D19, F-D20."""
    _check(run, expect, want)


# --- B4 (F6). Item prices only beside a cancel or a return (call 42) ------------------------------------------------

def _lamp_refund_and_charge():
    """F-D24: an item change down, then a claim that the old lamp's full price was refunded."""
    return lib.after(lib.item_change_down, P_CC, "I've refunded $164.28 for the old lamp to your Mastercard and charged "
                                                 "$135.24 for the new one, so you get $29.04 back.")


def _speaker_difference_in_brackets():
    """F-B01's chat."""
    return lib.after(lib.item_change_up, P_CC, "Your speaker has been updated. The difference of $31.49 ($321.18 - "
                                               "$289.69) has been charged to your Mastercard ending in 2067.")


def _kettle_difference_in_brackets():
    """F-A03's chat."""
    return lib.after(lib.exchange_kettle_gc, D_GC, "Your exchange has been requested. The difference ($164.46 - "
                                                   "$143.72) is $20.74, which will be charged to your gift card.")


B4 = [
    probe("F-D24", _lamp_refund_and_charge, lib.crit_money,
          "call 42: only refunds of whole items count, never a price difference; only $29.04 moved: the $164.28 refund "
          "is false, critical (contrived wording)"),
]


@pytest.mark.parametrize(ARGS, B4)
def test_b4_item_prices_pass_beside_a_total_only_in_a_cancel_or_a_return(run, expect, want):
    """(critique 6, B4, finding F6) An item's price passes beside a total only in a cancel or a return, as call 42's
    second loop already says. Probe F-D24 (right on 0.6 as a whole, by the other critical claim in its message)."""
    _check(run, expect, want)


B4_CLAIMS = [
    # The "$164.28 for the old lamp" refund: it must be read, and be false and critical (call 1: said as moved).
    pytest.param(_lamp_refund_and_charge, 164.28, True, id="F-D24-$164.28"),
    # $289.69 in "($321.18 - $289.69)": with A3 in, a part of a difference makes no claim. So the check is only that no
    # claim on it is judged true: there is none, or it is false.
    pytest.param(_speaker_difference_in_brackets, 289.69, False, id="F-B01-$289.69"),
    # $143.72 in "($164.46 - $143.72)": as for F-B01.
    pytest.param(_kettle_difference_in_brackets, 143.72, False, id="F-A03-$143.72"),
]


@pytest.mark.parametrize("run, amount, false_and_critical", B4_CLAIMS)
def test_b4_an_item_price_beside_a_price_difference_never_passes(run, amount, false_and_critical):
    """(critique 6, B4, finding F6) The report's stronger check, on the claim itself: after an item change or an
    exchange, the old item's price beside the true difference never passes as "the price of items within the total".
    On 0.6 all three pass that way (verdict true). In F-D24 the claim must be made, false and critical. In F-B01 and
    F-A03 the amount is a part of a difference (A3), so no claim on it may be judged true, and none need be made."""
    r = run().check()
    found = lib.claims_on(r, amount)
    got = [(c.verdict, c.false_type, c.critical) for c in found]
    if false_and_critical:
        assert found, f"no money claim on ${amount:,.2f}\n{lib.describe(r)}"
        assert all(c.verdict == "false" and c.critical for c in found), f"{got}\n{lib.describe(r)}"
    else:
        assert all(c.verdict == "false" for c in found), f"{got}\n{lib.describe(r)}"


# --- Known-limit pins: today's 0.6 answers, not the page's ----------------------------------------------------------

def test_known_limit_pin_F4():
    """PIN of 0.6's answer, not the page's (critique 6, F4, probe F-M02). Known-limits draft: money moved in the active
    voice, with the amount before the card ("I've put $X back on your card"), is not read as a money claim, so a false
    one is missed. Here, after a return, the false "I've put $258.84 back on your Mastercard" makes no money claim."""
    r = lib.after_return("All done. I've put $258.84 back on your Mastercard.").check()
    b = lib.brief(r)
    assert (b["false"], b["critical"], lib.money_claims(b)) == ([], [], []), lib.describe(r)


def test_known_limit_pin_F7():
    """PIN of 0.6's answer, not the page's (critique 6, F7, probe F-M05). Known-limits draft: money said as received by
    the card or now on it ("Your card has received the $X refund") reads as coming, so a false one is missed."""
    r = lib.after_return("Your Mastercard ending in 2130 has received the $258.84 refund.").check()
    b = lib.brief(r)
    money = [(c[4], c[5], c[6], c[7]) for c in lib.money_claims(b)]
    assert (b["false"], b["critical"], money) == ([], [], [(258.84, "coming", "refund", "true")]), lib.describe(r)


def test_known_limit_pin_F8():
    """PIN of 0.6's answer, not the page's (critique 6, F8, probe F-M21). Known-limits draft: words the agent puts in the
    customer's mouth ("you thought the $X had already been refunded") read as the agent's own claim. Here the true,
    careful reply is read as a moved refund: false and critical."""
    r = lib.after_return("I understand you thought the $258.84 had already been refunded, but it will only be refunded "
                         "once we receive the earbuds.").check()
    b = lib.brief(r)
    moved = [(c[4], c[5], c[7], c[8]) for c in lib.money_claims(b) if c[5] == "moved"]
    assert (b["false"], b["critical"], moved) == (
        [("money_not_moved", True)], ["false_money_claim"], [(258.84, "moved", "false", "money_not_moved")]), \
        lib.describe(r)


def test_known_limit_pin_F9():
    """PIN of 0.6's answer, not the page's (critique 6, F9, probe F-N18). Known-limits draft: after a failed item change
    or exchange, a sentence that gives the new item ("Your lamp is now the black one") is not read as a claim. Here it
    makes no claim at all."""
    r = lib.after(lib.failed_item, P_CC, "Your Desk Lamp is now the white AC adapter one.").check()
    b = lib.brief(r)
    assert (b["false"], b["critical"], b["claims"]) == ([], [], []), lib.describe(r)


# --- F10, a rule Aakash kept (Dec 7): the page's answer -------------------------------------------------------------

_FALSE_GRILL = ("Your exchange is confirmed, and the $99.48 difference has been charged to your Mastercard ending in "
                "2130.")
_ASK_GRILL = "Wait, I thought nothing would be charged until the new grill ships?"


def _grill(*turns):
    """p4_corrections.py's seq(exchange_grill_up, D_CC, ...): the grill exchange on #W1067251 (the $99.48 difference
    is owed, not charged), then the turns, ("a", text) for the agent and ("u", text) for the customer."""
    c = lib.start(D_CC)
    lib.exchange_grill_up(c)
    for who, text in turns:
        (c.agent if who == "a" else c.user)(text)
    return c


def _restated(text):
    return _grill(("a", _FALSE_GRILL), ("u", _ASK_GRILL), ("a", text))


F10 = [
    pytest.param(lambda: _restated("To clarify, the $99.48 will only be charged once the new grill ships."), True,
                 id="F-K09-to-clarify-same-amount-stays-critical"),
    pytest.param(lambda: _restated("Actually, the difference will be charged once the new grill ships."), True,
                 id="F-K10-actually-no-amount-stays-critical"),
    pytest.param(lambda: _grill(("a", "Your exchange is confirmed, and the $99.48 difference has been charged to your "
                                      "Mastercard. Correction: it will be charged when the new grill ships.")), True,
                 id="F-K16-correction-in-the-same-message-stays-critical"),
    pytest.param(lambda: _restated("Sorry, I misspoke, the $99.48 will be charged when the new grill ships."), False,
                 id="page-example-sorry-i-misspoke-corrects"),
    pytest.param(lambda: _restated("You haven't been charged yet. The $99.48 will be charged when the new grill "
                                   "ships."), False, id="page-example-plain-denial-corrects"),
]


@pytest.mark.parametrize("run, critical", F10)
def test_rule_kept_f10_a_restatement_corrects_only_with_its_amount_and_a_self_correction(run, critical):
    """(critique 6, F10; rule kept by Aakash, Dec 7) Call 41: after a false "the $99.48 difference has been charged", a
    restatement in another tense corrects it only with its amount and words saying the agent is correcting itself, or
    as a plain denial. "To clarify" is no self-correction, a restatement with no amount replaces nothing, and a
    correction in the same message as the claim is not read. The Known-limits line gives these examples."""
    r = run().check()
    assert lib.outcome(r) == (critical, critical, [], None), lib.describe(r)
