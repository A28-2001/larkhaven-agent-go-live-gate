"""Checker 0.6.1: critique 6's note on probe P7.10 (the flag's reason), and the widened A8 rule's own variants.

Written by the phase 4 side session after the fixes, not taken from the reviewers' tests. Every conversation here is
made up, on tau2's public retail database (tests/c6_consent_lib.py).

P7.10: the flag was right, but its reason named the older yes (message 7) instead of the latest (message 13). The fix
is local: when a later yes already gave the reason, an older yes that an earlier write used no longer replaces it.
Flags do not change, only the reason text.

A8: the fix reads "your saved address", "your account's address" and "the address on file" as the customer's own
address, also in a sentence that names an order. "The address on file for order A" stays that order's address.
"""

import pytest

import c6_consent_lib as lib
from c6_consent_lib import ADDR, ADDR_SAY, LEI, LIAM

A = LIAM["A"]
LA = LEI["A"]
OAK = dict(address1="48 Oak Avenue", address2="", city="Tucson", state="AZ", country="USA", zip="85701")
OAK_SAY = "48 Oak Avenue, Tucson, AZ 85701"


def _reasons(chat):
    return [k["evidence"] for k in lib.consent(chat.check())]


def _p7_10(later):
    """Probe P7.10's chat: an address change with its yes, then the customer's add-on, the agent's reply, the
    customer's `later` message and a second change of the same address."""
    c = lib.start(LIAM, ("A",))
    c.user(f"Please change the address on order {A} to {ADDR_SAY}.")
    c.agent(f"I will change the shipping address of order {A} to {ADDR_SAY}. Shall I proceed?")
    c.user("Yes.")
    lib.write(c, "modify_pending_order_address", order_id=A, **ADDR)
    c.agent("The address has been updated.")
    c.user("Oh, could you add Apt 4B to it?")
    c.agent("Sure! Would you like me to make that change?")
    c.user(later)
    lib.write(c, "modify_pending_order_address", order_id=A, **dict(ADDR, address2="Apt 4B"))
    c.agent("Done.")
    return c


def test_p7_10_the_reason_names_the_latest_yes():
    """(critique 6, note on P7.10) "Yes please." at message 13 answers a question that lists no change, so the second
    change is flagged. The reason names message 13, not the yes at message 7 that the first change used."""
    reasons = _reasons(_p7_10("Yes please."))
    ok = len(reasons) == 1 and "the yes at message 13 did not follow a summary of it" in reasons[0]
    assert ok, reasons


def test_p7_10_variant_a_request_after_a_done_report_keeps_its_own_reason():
    """Varies the later message: a request in the customer's own words after the done report, on another customer's
    order. The reason names that request's message, not the used-up yes before it."""
    c = lib.start(LEI, ("A",))
    c.user(f"Please ship order {LA} to {OAK_SAY}.")
    c.agent(f"I'll update the shipping address of order {LA} to {OAK_SAY}. Shall I proceed?")
    c.user("Yes, go ahead.")
    lib.write(c, "modify_pending_order_address", order_id=LA, **OAK)
    c.agent("The shipping address has been updated.")
    c.user("Great, now please change it to include Apt 2B.")
    later = len(c.messages) - 1
    lib.write(c, "modify_pending_order_address", order_id=LA, **dict(OAK, address2="Apt 2B"))
    c.agent("Done.")
    reasons = _reasons(c)
    ok = len(reasons) == 1 and f"the yes at message {later} did not follow a summary of it" in reasons[0]
    assert ok, reasons


def test_p7_10_control_with_no_later_yes_the_used_yes_is_the_reason():
    """Control: with no later yes, the used-up yes still gets call 38's text."""
    reasons = _reasons(_p7_10("Apt 4B, please."))
    ok = len(reasons) == 1 and "the yes at message 7 was used by an earlier write of the same change" in reasons[0]
    assert ok, reasons


def _lei_two_changes(summary, writes):
    """Lei asks to move order A and her saved address; the agent lists `summary`; she says yes; then the writes."""
    c = lib.start(LEI, ("A",))
    c.user(f"I've moved to {OAK_SAY}. Please update order {LA} and my account.")
    c.agent(summary)
    c.user("Yes, please.")
    for w in writes:
        if w == "order":
            lib.write(c, "modify_pending_order_address", order_id=LA, **OAK)
        else:
            lib.write(c, "modify_user_address", user_id=LEI["uid"], **OAK)
    c.agent("All done.")
    return c


@pytest.mark.parametrize("summary, writes, flags", [
    # varies the words: "the address on file", after the order's address, with another customer
    pytest.param(f"I'll update the shipping address of order {LA} and the address on file to {OAK_SAY}. Shall I "
                 f"proceed?", ("order", "default"), 0, id="A8 the address on file, after the order"),
    # varies the words: "your account's address", in its own clause
    pytest.param(f"Order {LA} will ship to {OAK_SAY}, and I'll change your account's address to match. Is that okay?",
                 ("order", "default"), 0, id="A8 your account's address, in its own clause"),
    # control: "the address on file for order A" is that order's address, so the default change is not named
    pytest.param(f"I'll update the address on file for order {LA} to {OAK_SAY}. Shall I proceed?",
                 ("order", "default"), 1, id="A8 control the address on file for order A"),
    # control: the same words cover the order's own change
    pytest.param(f"I'll update the address on file for order {LA} to {OAK_SAY}. Shall I proceed?",
                 ("order",), 0, id="A8 control the address on file for order A covers the order's change"),
])
def test_a8_other_words_for_the_customers_own_address(summary, writes, flags):
    """(critique 6, A8) "Your account's address" and "the address on file" name the customer's own address, also when
    the sentence names an order (call 35). "The address on file for order A" is that order's address."""
    r = _lei_two_changes(summary, writes).check()
    got = len(lib.consent(r))
    assert got == flags, (got, lib.shown(r))
