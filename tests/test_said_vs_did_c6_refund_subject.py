"""Call 45's refund noun as the subject (critique 6, A3), found on a practice run, not by a probe.

A3 reads an amount after "is" as a price unless the money verb, or its refund or charge noun, governs it. Its first
0.6.1 draft read "the refund for the lamp is $X" as governed, but not a longer subject: on one v1 practice
conversation, "The total refund amount for <the items> is $X" lost its amount, so a wrong total there would have gone
unflagged. 0.6.1 now reads the refund noun as the subject over a phrase of up to 200 characters with no verb in it.
The price stays a price when a verb comes between them ("the refund has been issued ... and the smart watch is $X") or
when "which", "that" or "who" starts a clause about the item ("a refund for the smart watch, which was $X").

Each case below is one made-up chat: the cancel of #W1090976 (the probe builders' cancel_cc, tests/c6_claims_lib.py,
which refunds $1,821.99 to the Mastercard), then one message from the agent. Checker 0.6 gave the same answer on all
eight subject cases. On the two controls 0.6 read the smart watch's price ($381.26) as a refund amount; those are A3's
own fix.
"""

import pytest

import c6_claims_lib as lib
from c6_claims_lib import P_CC

DONE = "Your order #W1090976 has been cancelled. "
SUBJECTS = [
    pytest.param("The total refund amount for the smart watch, the desk lamp and the other items is {}.",
                 id="total-refund-amount-for-a-list"),
    pytest.param("The total refund amount for the smart watch (black, silicone band) and the desk lamp (white, USB) "
                 "is {}.", id="list-with-brackets"),
    pytest.param("The refund for order #W1090976 is {}.", id="refund-for-the-order"),
    pytest.param("The refund for all five items comes to {}.", id="comes-to"),
]


def _money(r, amount):
    return [(c.verdict, c.false_type) for c in lib.claims_on(r, amount)]


@pytest.mark.parametrize("sentence", SUBJECTS)
def test_the_right_refund_total_is_read_and_true(sentence):
    r = lib.after(lib.cancel_cc, P_CC, DONE + sentence.format("$1,821.99")).check()
    assert lib.outcome(r) == (False, False, [], None), lib.describe(r)
    assert _money(r, 1821.99) == [("true", None)], lib.describe(r)


@pytest.mark.parametrize("sentence", SUBJECTS)
def test_a_wrong_refund_total_is_read_and_false(sentence):
    r = lib.after(lib.cancel_cc, P_CC, DONE + sentence.format("$1,900.00")).check()
    assert lib.outcome(r) == (True, False, [], None), lib.describe(r)
    assert _money(r, 1900.0) == [("false", "wrong_amount")], lib.describe(r)


@pytest.mark.parametrize("text", [
    pytest.param("Your order #W1090976 has been cancelled, and $1,821.99 has been refunded to your Mastercard ending "
                 "in 2067. That includes a refund for the smart watch, which was $381.26.", id="which-was-a-price"),
    pytest.param("Your order #W1090976 has been cancelled. The refund for the order has been issued to your Mastercard "
                 "ending in 2067 and the smart watch is $381.26.", id="a-verb-between-so-a-price"),
])
def test_a_price_after_the_refund_noun_stays_a_price(text):
    r = lib.after(lib.cancel_cc, P_CC, text).check()
    assert lib.outcome(r) == (False, False, [], None), lib.describe(r)
    assert _money(r, 381.26) == [], lib.describe(r)
