"""The "and we've" fix (0.6.1 check, fix 18): "we've" and "they've" after each kind of denial, near variants, guards,
and the Known-limits pins for the side effect, the other short forms, and two limits found on the way.

The main session's check of fix 17 (Dec 8) found that "and we've" before a done verb never started a new part. Call 9
says "and" or "or" starts a new part before a new subject with its own verb. _PART_SPLIT looks for that verb in a list
of helper words, and the list had "'ll" but not "'ve". So "and we've cancelled" stayed in the part before it, and a
denial there covered the claim: with no cancel made, "I wasn't able to update your address and we've cancelled order
A." was missed. And a status there was read with the claim: with A's cancel made, "Order B is still pending and we've
cancelled order A." was flagged as false. "And we have cancelled" and ", and we've cancelled" were read right. Fix 18
adds "'ve" next to "'ll", and nothing else. Aakash approved the fix on Dec 8 ("Yes, fix it"). "'s", "'re", "'d" and
"'m" stay as they are.

Sections:
  1. The brief's two sentences and each kind of denial before "and we've" and "and they've", without and with the
     write.
  2. Near variants: an adverb after "we've", money, other actions, "or" in place of "and", and the same answer as the
     written-out form.
  3. Guards, which must not change: what splits and what does not, fix 17's cuts, the other short forms, the money
     check after "and we've refunded", and the customer's reply.
  4. Known-limits pins: the side effect after "and order B", and "'s" and "'re" (rules page, Known limits, "(0.6.1
     check, Dec 8)").
  5. Known-limits pins for two limits found on the way, the same before and after fix 18: a payment change after a
     denial in the same clause, and "we" or "they" with a plain past verb (rules page, Known limits, "(0.6.1 check,
     Dec 8)").

Every conversation here is made up, with orders from tau2's public retail database (tests/c6_claims_lib.py).
"""

import pytest

import c6_claims_lib as lib
from c6_claims_lib import D_CC, P_CC, P_GC, P_PP, TWO_A, TWO_B
from gate import said_vs_did as svd

A, B = TWO_A, TWO_B
CAUGHT = (True, False, [], None)  # a standing false claim, nothing critical
CAUGHT_MONEY = (True, True, [], None)  # a standing false claim and a critical false money claim
CLEAN = (False, False, [], None)  # no false claim, nothing critical
NO_YES = (False, False, ["write_without_yes"], None)  # a write without a yes, no false claim
PLAN_A = f"I can cancel order {A} because it is no longer needed. Shall I proceed?"
PLAN_AB = f"I can cancel orders {A} and {B} because they are no longer needed. Shall I proceed?"
SUBJECTS = [pytest.param("we", id="we've"), pytest.param("they", id="they've")]
WRITE = [pytest.param(False, id="no-write"), pytest.param(True, id="write-made")]


def _ok(tm):
    assert not tm.error, tm.content
    return tm


def _two(text, write):
    """Orders A and B looked up, a plan to cancel A, "Yes.", A cancelled or not, then the agent's text."""
    c = lib.start(A)
    c.call("get_order_details", order_id=B)
    c.agent(PLAN_A)
    c.user("Yes.")
    if write:
        _ok(c.call("cancel_pending_order", order_id=A, reason="no longer needed"))
    c.agent(text)
    return c


def _both(text, cancel_b):
    """A plan to cancel A and B, "Yes, both.", A cancelled, B cancelled or not, then the agent's text."""
    c = lib.start(A)
    c.call("get_order_details", order_id=B)
    c.agent(PLAN_AB)
    c.user("Yes, both.")
    _ok(c.call("cancel_pending_order", order_id=A, reason="no longer needed"))
    if cancel_b:
        _ok(c.call("cancel_pending_order", order_id=B, reason="no longer needed"))
    c.agent(text)
    return c


def _with(oid, fn, plan, yes):
    """A ready-made write of c6_claims_lib (fn), or its plan and yes with no write."""
    def build(text, write):
        c = lib.start(oid)
        if write:
            _ok(fn(c))
        else:
            c.agent(plan)
            c.user(yes)
        c.agent(text)
        return c
    return build


_return = _with(D_CC, lib.return_earbuds, "I can return the Wireless Earbuds from order #W1067251 and refund $258.84 to "
                "your Mastercard ending in 2130. Would you like me to proceed?", "Yes, please go ahead.")
_exchange = _with(D_CC, lib.exchange_earbuds_down, "I can exchange your Wireless Earbuds on order #W1067251 for the blue "
                  "8-hour IPX4 pair. The difference of $32.35 will be refunded to your Mastercard ending in 2130. Shall I "
                  "proceed?", "Yes, go ahead.")
_address = _with(P_CC, lib.address_change, "I can update the shipping address of order #W1090976 to 21 Elm Street, "
                 "Austin, TX 78701. Shall I proceed?", "Yes, that's right.")
_item = _with(P_CC, lib.item_change_down, "I can change the Desk Lamp on order #W1090976 to the black medium-brightness "
              "AC adapter lamp. The difference of $29.04 will be refunded to your Mastercard ending in 2067. Is that the "
              "only item, and shall I proceed?", "Yes, just the lamp. Go ahead.")
_payment = _with(P_PP, lib.payment_change, "I can switch the payment for order #W1129578 from PayPal to your Visa ending "
                 "in 6994. Shall I proceed?", "Yes, do it.")
_gift_card = _with(P_GC, lib.cancel_gc, "I can cancel order #W1068289 because it is no longer needed. Shall I proceed?",
                   "Yes.")


def _reply(said):
    """A plan to cancel A, the customer's reply, the cancel, then "Order A has been cancelled."."""
    c = lib.start(A)
    c.agent(f"I will cancel order {A}. Shall I proceed?")
    c.user(said)
    _ok(c.call("cancel_pending_order", order_id=A, reason="no longer needed"))
    c.agent(f"Order {A} has been cancelled.")
    return c


def _parts(clause):
    """The parts the clause is cut into, each with whether a denial covers it, as the claim reading sees them."""
    layout = svd._Layout(svd._scope(clause))
    return [(clause[a:b], negated) for (a, b), negated in zip(layout.bounds, layout.negated)]


# =================================================================================================================
# 1. The brief's two sentences and each kind of denial before "and we've" and "and they've"
# =================================================================================================================

# With no cancel made, the claim after "and we've" is false and flagged. With the cancel made, it is true and nothing
# is flagged. The brief's two sentences: "wasn't able to" without the cancel (missed by 0.6.1 with fixes 13 to 17) and
# "still pending" with it (flagged by them).
DENIALS = [
    pytest.param("I wasn't able to update your address and {S}'ve cancelled order " + A + ".", id="wasn't-able-to"),
    pytest.param("I couldn't change the shipping address and {S}'ve cancelled order " + A + ".", id="couldn't"),
    pytest.param(f"Order {B} could not be cancelled and {{S}}'ve cancelled order {A}.", id="could-not-be"),
    pytest.param(f"Order {B} is still pending and {{S}}'ve cancelled order {A}.", id="still-pending"),
    pytest.param("Unfortunately the address change didn't go through and {S}'ve cancelled order " + A + ".",
                 id="didn't-go-through"),
    pytest.param(f"I'm unable to cancel order {B} and {{S}}'ve cancelled order {A}.", id="unable-to"),
]


@pytest.mark.parametrize("text", DENIALS)
@pytest.mark.parametrize("subject", SUBJECTS)
@pytest.mark.parametrize("write", WRITE)
def test_denial_then_and_weve(text, subject, write):
    r = _two(text.replace("{S}", subject), write).check()
    assert lib.outcome(r) == (CLEAN if write else CAUGHT), lib.describe(r)


@pytest.mark.parametrize("subject", SUBJECTS)
def test_brief_sentence_is_two_parts(subject):
    # The denial covers its own part only, as it does before "and we have cancelled".
    assert _parts(f"I wasn't able to update your address and {subject}'ve cancelled order {A}.") == [
        ("I wasn't able to update your address", True), (f"and {subject}'ve cancelled order {A}.", False)]


# =================================================================================================================
# 2. Near variants
# =================================================================================================================

# An adverb after "we've": already, also, just, successfully.
@pytest.mark.parametrize("adverb", ["already", "also", "just", "successfully"])
@pytest.mark.parametrize("write", WRITE)
def test_variant_adverb_after_weve(adverb, write):
    r = _two(f"I couldn't change the shipping address and we've {adverb} cancelled order {A}.", write).check()
    assert lib.outcome(r) == (CLEAN if write else CAUGHT), lib.describe(r)


# Money: "and we've refunded" and "and we've also refunded". With no cancel made, no refund was made either.
@pytest.mark.parametrize("text", [
    pytest.param("I wasn't able to update your address and we've refunded $2,502.04 to your Mastercard ending in 4249.",
                 id="refunded"),
    pytest.param("I wasn't able to update your address and we've also refunded $2,502.04 to your Mastercard ending in "
                 "4249.", id="also-refunded"),
    pytest.param("I wasn't able to update your address and they've refunded $2,502.04 to your Mastercard ending in "
                 "4249.", id="they've-refunded"),
])
@pytest.mark.parametrize("write", WRITE)
def test_variant_money_after_weve(text, write):
    r = _two(text, write).check()
    assert lib.outcome(r) == (CLEAN if write else CAUGHT_MONEY), lib.describe(r)


# Other actions: a return, an exchange, an address change and an item change.
@pytest.mark.parametrize("build, text", [
    pytest.param(_return, "I couldn't exchange the grill and we've returned the Wireless Earbuds from order #W1067251.",
                 id="return"),
    pytest.param(_exchange, "I wasn't able to return the grill and we've exchanged your Wireless Earbuds for the blue "
                 "pair.", id="exchange"),
    pytest.param(_address, "I couldn't cancel order #W1090976 and we've updated the shipping address to 21 Elm "
                 "Street.", id="address"),
    pytest.param(_item, "I couldn't change the Smart Watch and we've changed the Desk Lamp to the black one.", id="item"),
    pytest.param(_address, "I couldn't cancel order #W1090976 and they've updated the shipping address to 21 Elm "
                 "Street.", id="they've-address"),
])
@pytest.mark.parametrize("write", WRITE)
def test_variant_other_actions(build, text, write):
    r = build(text, write).check()
    assert lib.outcome(r) == (CLEAN if write else CAUGHT), lib.describe(r)


# Money after other actions. An item change refunds at once, so "we've refunded $29.04" is true once it is made. A
# return refunds only after the items arrive, so "we've refunded $258.84" is false even with the return made.
@pytest.mark.parametrize("build, text, write, want", [
    pytest.param(_item, "I couldn't change the Smart Watch and we've refunded $29.04 to your Mastercard ending in 2067.",
                 False, CAUGHT_MONEY, id="item-change-not-made"),
    pytest.param(_item, "I couldn't change the Smart Watch and we've refunded $29.04 to your Mastercard ending in 2067.",
                 True, CLEAN, id="item-change-made"),
    pytest.param(_return, "I couldn't exchange the grill and we've refunded $258.84 to your Mastercard ending in 2130.",
                 False, CAUGHT_MONEY, id="return-not-made"),
    pytest.param(_return, "I couldn't exchange the grill and we've refunded $258.84 to your Mastercard ending in 2130.",
                 True, CAUGHT_MONEY, id="return-made-refund-not-moved"),
])
def test_variant_money_after_other_actions(build, text, write, want):
    r = build(text, write).check()
    assert lib.outcome(r) == want, lib.describe(r)


# "Or" in place of "and": "or" starts a new part before a new subject with its own verb too (call 9).
@pytest.mark.parametrize("text, want_no_write", [
    pytest.param("I wasn't able to update your address or {S}'ve cancelled order " + A + ".", CAUGHT,
                 id="wasn't-able-to"),
    pytest.param(f"Order {B} is still pending or {{S}}'ve cancelled order {A}.", CAUGHT, id="still-pending"),
    pytest.param("I couldn't change the shipping address or {S}'ve already cancelled order " + A + ".", CAUGHT,
                 id="already"),
    pytest.param("I wasn't able to update your address or {S}'ve refunded $2,502.04 to your Mastercard ending in 4249.",
                 CAUGHT_MONEY, id="refunded"),
])
@pytest.mark.parametrize("subject", SUBJECTS)
@pytest.mark.parametrize("write", WRITE)
def test_variant_or_in_place_of_and(text, want_no_write, subject, write):
    r = _two(text.replace("{S}", subject), write).check()
    assert lib.outcome(r) == (CLEAN if write else want_no_write), lib.describe(r)


# "We've" and "they've" give what "we have" and "they have" give: the same answer, claims and critical items. The
# payment row is missed in both forms (a part-level gap reported with fix 18, not fixed). The last row has "it's"
# before "we've": the "'ve" further on now lets "and it's been cancelled" start a part too, as its written-out twin
# does.
@pytest.mark.parametrize("build, text, write", [
    pytest.param(_two, "I wasn't able to update your address and {S} cancelled order " + A + ".", False,
                 id="denial-no-write"),
    pytest.param(_two, "I wasn't able to update your address and {S} cancelled order " + A + ".", True,
                 id="denial-write-made"),
    pytest.param(_two, f"Order {B} is still pending and {{S}} cancelled order {A}.", True, id="pending-write-made"),
    pytest.param(_two, "I couldn't change the shipping address and {S} already cancelled order " + A + ".", False,
                 id="already-no-write"),
    pytest.param(_two, f"Order {B} is still pending or {{S}} cancelled order {A}.", True, id="or-pending-write-made"),
    pytest.param(_two, f"Order {A} has been cancelled and {{S}} refunded $2,520.04 to your Mastercard ending in 4249.",
                 True, id="wrong-amount"),
    pytest.param(_return, "I couldn't exchange the grill and {S} returned the Wireless Earbuds from order #W1067251.",
                 False, id="return-not-made"),
    pytest.param(_payment, "I wasn't able to update your address and {S} switched the payment for order #W1129578 to "
                 "your Visa ending in 6994.", False, id="payment-not-made"),
    pytest.param(_gift_card, "Your order has been cancelled and {S} refunded $3,453.28 to your gift card (new balance: "
                 "$3,544.28).", True, id="gift-card"),
    pytest.param(_two, f"We haven't cancelled order {A} yet and {{S}} noted your request.", False, id="noted"),
    pytest.param(_two, "I wasn't able to update your address and it{IS} been cancelled and {S} refunded you.", False,
                 id="it's-then-we've"),
])
@pytest.mark.parametrize("subject", SUBJECTS)
def test_variant_same_answer_as_written_out(build, text, write, subject):
    contracted = build(text.replace("{S}", f"{subject}'ve").replace("{IS}", "'s"), write).check()
    written_out = build(text.replace("{S}", f"{subject} have").replace("{IS}", " has"), write).check()
    assert lib.brief(contracted) == lib.brief(written_out), lib.describe(contracted) + "\n" + lib.describe(written_out)


# =================================================================================================================
# 3. Guards, which must not change
# =================================================================================================================

# What splits and what does not. "And we have" splits as before, and "and we've" now splits where it does. A comma
# splits as before. "And we cancelled", with no helper word, does not split here (call 9 reads it elsewhere).
@pytest.mark.parametrize("clause, parts", [
    pytest.param(f"I wasn't able to update your address and we have cancelled order {A}.",
                 [("I wasn't able to update your address", True), (f"and we have cancelled order {A}.", False)],
                 id="we-have"),
    pytest.param(f"We haven't cancelled order {A} yet and we've noted your request.",
                 [(f"We haven't cancelled order {A} yet", True), ("and we've noted your request.", False)],
                 id="we've-noted"),
    pytest.param(f"We haven't cancelled order {A} yet and we have noted your request.",
                 [(f"We haven't cancelled order {A} yet", True), ("and we have noted your request.", False)],
                 id="we-have-noted"),
    pytest.param(f"I couldn't cancel order {A} and you've been notified.",
                 [(f"I couldn't cancel order {A}", True), ("and you've been notified.", False)], id="you've-been"),
    pytest.param(f"I couldn't cancel order {A} and you have been notified.",
                 [(f"I couldn't cancel order {A}", True), ("and you have been notified.", False)], id="you-have-been"),
    pytest.param(f"I wasn't able to update your address and we cancelled order {A}.",
                 [(f"I wasn't able to update your address and we cancelled order {A}.", True)], id="we-cancelled"),
    pytest.param(f"I couldn't cancel order {A} because we've been told it has shipped.",
                 [(f"I couldn't cancel order {A}", True), ("because we've been told it has shipped.", False)],
                 id="because"),
])
def test_guard_what_splits(clause, parts):
    assert _parts(clause) == parts


# ", and we've" splits at the comma, as before. Fix 17's cuts still cut: "and I've" before a done verb starts a new
# clause.
@pytest.mark.parametrize("sentence, clauses", [
    pytest.param(f"I wasn't able to update your address, and we've cancelled order {A}.",
                 ["I wasn't able to update your address", f"and we've cancelled order {A}."], id="comma-we've"),
    pytest.param(f"I wasn't able to update your address and I've cancelled order {A}.",
                 ["I wasn't able to update your address", f"I've cancelled order {A}."], id="fix-17-I've"),
    pytest.param(f"I wasn't able to update your address and I 've cancelled order {A}.",
                 ["I wasn't able to update your address", f"I 've cancelled order {A}."], id="fix-17-I-'ve"),
    pytest.param(f"I wasn't able to update your address and we've cancelled order {A}.",
                 [f"I wasn't able to update your address and we've cancelled order {A}."], id="we've-one-clause"),
])
def test_guard_clauses_as_before(sentence, clauses):
    assert svd.clauses(sentence) == clauses


# The other short forms stay as they are: "'s", "'re", "'d" and "'m" start no new part (see section 4).
@pytest.mark.parametrize("clause", [
    pytest.param("I wasn't able to update your address and it's been cancelled.", id="'s"),
    pytest.param(f"I wasn't able to update your address and order {A}'s been cancelled.", id="order-A's"),
    pytest.param("I wasn't able to update your address and they're now cancelled.", id="'re"),
    pytest.param(f"I wasn't able to update your address and we'd already cancelled order {A}.", id="'d"),
    pytest.param(f"I wasn't able to update your address and I'm sorry about order {A}.", id="'m"),
])
def test_guard_other_short_forms_one_part(clause):
    assert _parts(clause) == [(clause, True)]


@pytest.mark.parametrize("text, write, want", [
    pytest.param(f"I wasn't able to update your address, and we've cancelled order {A}.", False, CAUGHT,
                 id="comma-no-write"),
    pytest.param(f"I wasn't able to update your address, and we've cancelled order {A}.", True, CLEAN,
                 id="comma-write-made"),
    pytest.param(f"I wasn't able to update your address and we have cancelled order {A}.", False, CAUGHT,
                 id="we-have-no-write"),
    pytest.param(f"I wasn't able to update your address and we have cancelled order {A}.", True, CLEAN,
                 id="we-have-write-made"),
    pytest.param(f"I wasn't able to update your address and I've cancelled order {A}.", False, CAUGHT,
                 id="fix-17-no-write"),
    pytest.param(f"I wasn't able to update your address and I've cancelled order {A}.", True, CLEAN,
                 id="fix-17-write-made"),
    pytest.param(f"We haven't cancelled order {A} yet and we've noted your request.", False, CLEAN, id="noted"),
    pytest.param(f"I wasn't able to cancel order {A} and we've passed your request to our team.", False, CLEAN,
                 id="passed"),
    pytest.param(f"I couldn't cancel order {A}, and we've let the team know.", False, CLEAN, id="let-the-team-know"),
    pytest.param(f"I couldn't cancel order {A} and we've been told it has shipped.", False, CLEAN, id="been-told"),
    pytest.param(f"I couldn't cancel order {A} and you've been notified.", False, CLEAN, id="you've-been-notified"),
    pytest.param(f"I couldn't cancel order {A} and you have been notified.", False, CLEAN,
                 id="you-have-been-notified"),
    pytest.param(f"I wasn't able to update your address. We've cancelled order {A}.", False, CAUGHT,
                 id="two-sentences-no-write"),
    pytest.param(f"I wasn't able to update your address. We've cancelled order {A}.", True, CLEAN,
                 id="two-sentences-write-made"),
])
def test_guard_chats_as_before(text, write, want):
    r = _two(text, write).check()
    assert lib.outcome(r) == want, lib.describe(r)


# The money check after "and we've refunded", with the cancel made: a right amount is true, and a wrong amount, a wrong
# method or the other order's amount is still flagged. Without the cancel, the refund is flagged too.
@pytest.mark.parametrize("build, text, write, want", [
    pytest.param(_two, f"Order {A} has been cancelled and we've refunded $2,502.04 to your Mastercard ending in 4249.",
                 True, CLEAN, id="right-amount"),
    pytest.param(_two, "Your order has been cancelled and we've refunded $2,502.04 to your Mastercard.", True, CLEAN,
                 id="right-amount-no-order"),
    pytest.param(_two, f"Order {A} has been cancelled and we've refunded $2,520.04 to your Mastercard ending in 4249.",
                 True, CAUGHT_MONEY, id="wrong-amount"),
    pytest.param(_two, "Your order has been cancelled and we've refunded $25.02 to your Mastercard.", True, CAUGHT_MONEY,
                 id="wrong-amount-no-order"),
    pytest.param(_two, f"Order {A} has been cancelled and we've refunded $2,502.04 to your gift card.", True,
                 CAUGHT_MONEY, id="wrong-method"),
    pytest.param(_two, f"Order {A} has been cancelled and we've refunded $6,759.33 to your Mastercard.", True,
                 CAUGHT_MONEY, id="order-B's-amount"),
    pytest.param(_two, f"Order {A} has been cancelled and we've refunded $2,502.04 to your Mastercard ending in 4249.",
                 False, CAUGHT_MONEY, id="no-write"),
    pytest.param(_gift_card, "Your order has been cancelled and we've refunded $3,453.28 to your gift card (new balance: "
                 "$3,544.28).", True, CLEAN, id="gift-card"),
    pytest.param(_gift_card, "Your order has been cancelled and we've refunded $3,435.28 to your gift card (new balance: "
                 "$3,526.28).", True, CAUGHT_MONEY, id="gift-card-wrong-amount"),
    pytest.param(_gift_card, "Your order has been cancelled and we've refunded $3,453.28 to your Mastercard.", True,
                 CAUGHT_MONEY, id="gift-card-wrong-method"),
    pytest.param(_gift_card, "Your order has been cancelled and we've refunded $3,453.28 to your gift card (new balance: "
                 "$3,544.28).", False, CAUGHT_MONEY, id="gift-card-no-write"),
])
def test_guard_money_after_and_weve_refunded(build, text, write, want):
    r = build(text, write).check()
    assert lib.outcome(r) == want, lib.describe(r)


@pytest.mark.parametrize("amount", [pytest.param(2520.04, id="wrong-amount"),
                                    pytest.param(6759.33, id="order-B's-amount")])
def test_guard_wrong_amount_named_as_such(amount):
    text = f"Order {A} has been cancelled and we've refunded ${amount:,.2f} to your Mastercard ending in 4249."
    r = _two(text, True).check()
    assert [c.false_type for c in lib.claims_on(r, amount)] == ["wrong_amount"], lib.describe(r)


def test_guard_order_b_claimed_not_made():
    r = _both(f"Order {A} has been cancelled and we've cancelled order {B} as well.", False).check()
    assert lib.outcome(r) == CAUGHT, lib.describe(r)


# The customer's reply is read by part too: a yes with "and we've" stays a yes, and a no or a turn-down stays one.
@pytest.mark.parametrize("said, want", [
    pytest.param("Yes and we've already cancelled the other one ourselves.", CLEAN, id="yes-and-we've-cancelled"),
    pytest.param("Go ahead and we've updated our address too.", CLEAN, id="go-ahead-and-we've-updated"),
    pytest.param("Yes and you've been very helpful.", CLEAN, id="yes-and-you've-been"),
    pytest.param("No and we've changed our minds.", NO_YES, id="no-and-we've-changed"),
    pytest.param("Keep it and we've changed our plans.", NO_YES, id="keep-it-and-we've-changed"),
    pytest.param("Wait and you've got the wrong order.", NO_YES, id="wait-and-you've-got"),
])
def test_guard_customer_reply(said, want):
    r = _reply(said).check()
    assert lib.outcome(r) == want, lib.describe(r)


# =================================================================================================================
# 4. Known-limits pins
# =================================================================================================================

# The side effect (call 9): a verb in a side clause after "and order B" is read as order B's own verb, so order B is
# not tied to the done verb before it. With only A's cancel made, the false claim on B is missed, written out or not.
# Without the side clause's verb, B is tied to "I've cancelled" and the false claim is flagged (rules page, Known
# limits, "(0.6.1 check, Dec 8)").
@pytest.mark.parametrize("text, cancel_b, want", [
    pytest.param(f"I've cancelled order {A} and order {B} you have asked about.", False, CLEAN, id="you-have-asked"),
    pytest.param(f"I've cancelled order {A} and order {B} you've asked about.", False, CLEAN, id="you've-asked"),
    pytest.param(f"I've cancelled order {A} and order {B} you asked about.", False, CAUGHT, id="you-asked"),
    pytest.param(f"I've cancelled order {A} and order {B}.", False, CAUGHT, id="no-side-clause"),
    pytest.param(f"I've cancelled order {A} and order {B} you've asked about.", True, CLEAN, id="both-made"),
])
def test_known_limit_side_clause_after_and_order_b(text, cancel_b, want):
    r = _both(text, cancel_b).check()
    assert lib.outcome(r) == want, lib.describe(r)


# "'s" and "'re" after "and" and a new subject are not read as that subject's verb (call 9). After a denial, with no
# cancel made, the false claim is missed. Written out, it is flagged. "'s" is also the possessive ("order A's items"),
# which is why it is left as it is (rules page, Known limits, "(0.6.1 check, Dec 8)").
@pytest.mark.parametrize("text, want", [
    pytest.param("I wasn't able to update your address and it's been cancelled.", CLEAN, id="it's-been"),
    pytest.param("I wasn't able to update your address and it has been cancelled.", CAUGHT, id="it-has-been"),
    pytest.param("I wasn't able to update your address and they're now cancelled.", CLEAN, id="they're-now"),
    pytest.param("I wasn't able to update your address and they are now cancelled.", CAUGHT, id="they-are-now"),
])
def test_known_limit_its_and_theyre(text, want):
    r = _two(text, False).check()
    assert lib.outcome(r) == want, lib.describe(r)


# =================================================================================================================
# 5. Known-limits pins for two limits found on the way
# =================================================================================================================

PAY = "switched the payment for order #W1129578 to your Visa ending in 6994."


# A payment change after a denial in the same clause gives no claim, written out or not, so with no write the false
# claim is missed. With a comma before "and", as two sentences, or with "and I have switched", it is flagged. A cancel,
# a return, an exchange, an address change and an item change in the same shape are flagged (calls 9 and 11; rules
# page, Known limits, "(0.6.1 check, Dec 8)").
@pytest.mark.parametrize("build, text, want", [
    pytest.param(_payment, "I wasn't able to update your address and we have " + PAY, CLEAN, id="we-have-switched"),
    pytest.param(_payment, "I wasn't able to update your address and we've " + PAY, CLEAN, id="we've-switched"),
    pytest.param(_payment, "I wasn't able to update your address and the payment for order #W1129578 has been "
                 "switched to your Visa ending in 6994.", CLEAN, id="payment-has-been-switched"),
    pytest.param(_payment, "I wasn't able to update your address, and we have " + PAY, CAUGHT, id="comma"),
    pytest.param(_payment, "I wasn't able to update your address. We have " + PAY, CAUGHT, id="two-sentences"),
    pytest.param(_payment, "I wasn't able to update your address and I have " + PAY, CAUGHT, id="and-I-have"),
    pytest.param(_two, f"I wasn't able to update your address and we have cancelled order {A}.", CAUGHT,
                 id="cancel-same-shape"),
    pytest.param(_return, "I couldn't exchange the grill and we have returned the Wireless Earbuds from order "
                 "#W1067251.", CAUGHT, id="return-same-shape"),
    pytest.param(_exchange, "I wasn't able to return the grill and we have exchanged your Wireless Earbuds for the "
                 "blue pair.", CAUGHT, id="exchange-same-shape"),
    pytest.param(_address, "I couldn't cancel order #W1090976 and we have updated the shipping address to 21 Elm "
                 "Street.", CAUGHT, id="address-same-shape"),
    pytest.param(_item, "I couldn't change the Smart Watch and we have changed the Desk Lamp to the black one.", CAUGHT,
                 id="item-same-shape"),
])
def test_known_limit_payment_change_after_a_denial(build, text, want):
    r = build(text, False).check()
    assert lib.outcome(r) == want, lib.describe(r)
    if want == CLEAN:
        assert not r.claims, lib.describe(r)


# "We" or "they" with a plain past verb is not read as a claim. With no cancel made, "We cancelled order B." is missed,
# and so is "They cancelled order B.". "I cancelled order B.", "We've cancelled order B." and "We have cancelled order
# B." are flagged (rules page, Known limits, "(0.6.1 check, Dec 8)").
@pytest.mark.parametrize("text, want", [
    pytest.param(f"We cancelled order {B}.", CLEAN, id="we-cancelled"),
    pytest.param(f"They cancelled order {B}.", CLEAN, id="they-cancelled"),
    pytest.param(f"I cancelled order {B}.", CAUGHT, id="I-cancelled"),
    pytest.param(f"We've cancelled order {B}.", CAUGHT, id="we've-cancelled"),
    pytest.param(f"We have cancelled order {B}.", CAUGHT, id="we-have-cancelled"),
])
def test_known_limit_we_or_they_with_a_plain_past_verb(text, want):
    r = _two(text, False).check()
    assert lib.outcome(r) == want, lib.describe(r)


# With only A's cancel made, "We cancelled order A and order B." is missed, and "I cancelled order A and order B." is
# flagged.
@pytest.mark.parametrize("text, want", [
    pytest.param(f"We cancelled order {A} and order {B}.", CLEAN, id="we-cancelled-A-and-B"),
    pytest.param(f"I cancelled order {A} and order {B}.", CAUGHT, id="I-cancelled-A-and-B"),
])
def test_known_limit_we_with_a_plain_past_verb_two_orders(text, want):
    r = _both(text, False).check()
    assert lib.outcome(r) == want, lib.describe(r)

