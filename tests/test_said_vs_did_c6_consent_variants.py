"""Near variants of the critique 6 consent fixes for checker 0.6.1 (critique 6: "fix rules, not phrases").

The critique asks for each fix's probes as tests (tests/test_said_vs_did_c6_consent.py) plus 2 or 3 near variants.
These cases are written from each fix's rule, not copied from a probe. They change the wording, the order, the
customer, the item or the shape of the sentence in ways the rule says give the same answer. A case named "control"
is a near chat the rule must leave as it is. Each case has one comment line saying what it varies. The expected
answers follow the rule text in critique-6-2026-12-07.md and docs/checker_rules.md (calls 34 to 36 and 40).

Every conversation here is made up. Most use reviewer Y's second customer, Lei Li, from tau2's public retail database
(tests/c6_consent_lib.py), so the customer, orders, items and amounts differ from the probes'.
"""

import pytest

import c6_consent_lib as lib
from c6_consent_lib import LEI

LE = LEI
LA, LC, LD = LE["A"], LE["C"], LE["D"]
OAK = dict(address1="48 Oak Avenue", address2="", city="Tucson", state="AZ", country="USA", zip="85701")
OAK_SAY = "48 Oak Avenue, Tucson, AZ 85701"
BOTTLE = "6974536207"        # in Lei's order D: Water Bottle (750ml, plastic, blue), $49.30
SUNGLASSES = "4548300368"    # in Lei's order D: Sunglasses, $287.79


def test_the_variant_customer_orders_and_items_fit_tau2s_public_database():
    """Not a variant. Lei's orders and items, as tau2's public retail database has them."""
    db = lib.DB
    lei = db.users[LE["uid"]]
    assert (lei.email, lei.name.first_name, lei.name.last_name, lei.address.zip) == (
        LE["email"], LE["first"], LE["last"], LE["zip"])
    seen = {o: (db.orders[o].user_id, db.orders[o].status, [p.payment_method_id for p in db.orders[o].payment_history])
            for o in (LA, LC, LD)}
    assert seen == {LA: (LE["uid"], "pending", [LE["pp"]]), LC: (LE["uid"], "pending", [LE["pp"]]),
                    LD: (LE["uid"], "delivered", [LE["cc"]])}
    items = {it.item_id: it for it in db.orders[LD].items}
    assert (items[BOTTLE].name, items[BOTTLE].price, items[SUNGLASSES].name) == ("Water Bottle", 49.30, "Sunglasses")


def _expect(chat, consent, identity=None):
    """Assert the number of consent flags, and of identity flags when given."""
    r = chat.check()
    got_consent, got_identity = len(lib.consent(r)), len(lib.identity(r))
    ok = got_consent == consent and (identity is None or got_identity == identity)
    assert ok, (f"consent flags {got_consent} (expected {consent}), identity flags {got_identity} (expected "
                f"{identity})", lib.shown(r))


def case(name, build, consent, identity=None):
    return pytest.param(build, consent, identity, id=name)


ARGS = "build, consent, identity"


def lei(orders, request, *turns, writes):
    """Lei gives her email and the agent opens the orders. She asks, then the turns (agent first), then the writes."""
    c = lib.start(LE, orders)
    c.user(request)
    for k, t in enumerate(turns):
        (c.agent if k % 2 == 0 else c.user)(t)
    for w in writes:
        w(c)
    c.agent("Done.")
    return c


def cancel_a(c):
    lib.write(c, "cancel_pending_order", order_id=LA, reason="no longer needed")


def cancel_c(c):
    lib.write(c, "cancel_pending_order", order_id=LC, reason="ordered by mistake")


def cancel_c_no_longer_needed(c):
    lib.write(c, "cancel_pending_order", order_id=LC, reason="no longer needed")


def return_bottle(c):
    lib.write(c, "return_delivered_order_items", order_id=LD, item_ids=[BOTTLE], payment_method_id=LE["cc"])


def return_sunglasses(c):
    lib.write(c, "return_delivered_order_items", order_id=LD, item_ids=[SUNGLASSES], payment_method_id=LE["cc"])


def oak_order(c):
    lib.write(c, "modify_pending_order_address", order_id=LA, **OAK)


def oak_default(c):
    lib.write(c, "modify_user_address", user_id=LE["uid"], **OAK)


def pay_visa(c):
    lib.write(c, "modify_pending_order_payment", order_id=LA, payment_method_id=LE["cc"])


ASK_RETURN = f"I'd like to return the water bottle from order {LD}, it leaks."
ASK_CANCEL_C = f"Please cancel order {LC}, I ordered the laptop by mistake."
ASK_CANCEL_A = f"Please cancel order {LA}, I don't need it anymore."
ASK_ADDRESS = f"Please send order {LA} to {OAK_SAY} instead."
ASK_MOVED = f"I've moved to {OAK_SAY}. Please update my account and order {LA}."
RETURN_PLAN = (f"For order {LD}, I'll return the Water Bottle (750ml, plastic, blue), and the $49.30 refund will go "
               f"back to your Visa ending in 2697 once it arrives.")
CANCEL_C_PLAN = (f"Order {LC} (Laptop, $2,749.56) is pending. I will cancel it with the reason 'ordered by mistake', "
                 f"and the $2,749.56 will go back to your PayPal account.")
CANCEL_A_PLAN = (f"Order {LA} is pending (Electric Kettle, Bluetooth Speaker, Water Bottle, Office Chair, Makeup Kit; "
                 f"$1,252.16). I will cancel it with the reason 'no longer needed', and the $1,252.16 will go back to "
                 f"your PayPal account.")
ADDRESS_PLAN = (f"I will change the shipping address of order {LA} from 604 Pine Lane, Suite 907, Phoenix, AZ 85033 "
                f"to {OAK_SAY}.")
BOTH_PLAN = (f"I will cancel orders {LA} (Electric Kettle, Bluetooth Speaker, Water Bottle, Office Chair, Makeup Kit) "
             f"and {LC} (Laptop) with the reason 'no longer needed'.")


# --- A4 (Y2, Y12): an offer that asks whether the customer wants a write, either subject, with fillers; an approval
# question with fillers ------------------------------------------------------------------------------------------------

A4 = [
    # varies the write (a return), the customer and the filler: "Do you still want to ...?"
    case("A4 do you still want to return it", lambda: lei(
        ("D",), ASK_RETURN, RETURN_PLAN + " Do you still want to return it?", "Yes.", writes=[return_bottle]), 0),
    # varies the subject to "we" and the write (an address change), the plan and the question in one sentence
    case("A4 should we update the shipping address", lambda: lei(
        ("A",), ASK_ADDRESS, f"Should we update the shipping address on order {LA} to {OAK_SAY}?", "Yes, please.",
        writes=[oak_order]), 0),
    # varies the approval question's fillers ("listed above") and the write (a payment change)
    case("A4 is everything listed above accurate", lambda: lei(
        ("A",), f"Can I pay for order {LA} with my Visa instead of PayPal?",
        f"For order {LA}, I'll switch the payment from your PayPal account to your Visa ending in 2697, and PayPal gets "
        f"the $1,252.16 back. Is everything listed above accurate?", "Yes, it is.", writes=[pay_visa]), 0),
    # control: "Would you also like to ...?" that offers no write (an email copy) asks for no yes
    case("A4 control would you also like to get these details by email", lambda: lei(
        ("C",), f"Can order {LC} still be cancelled?",
        f"Order {LC} (the Laptop, $2,749.56) is pending, so it can be cancelled, and the money would go back to your "
        f"PayPal. Would you also like to get these details by email?", "Yes, please.", writes=[cancel_c]), 1),
    # control: a which-question with "would you like to" asks whether nothing, so it is no summary
    case("A4 control which of your orders would you like to cancel", lambda: lei(
        ("C",), "I want to cancel one of my orders.", "Which of your pending orders would you like to cancel?",
        f"Yes, order {LC}, the laptop one. Please cancel it.", writes=[cancel_c]), 1),
]


@pytest.mark.parametrize(ARGS, A4)
def test_a4_variants(build, consent, identity):
    """(critique 6, A4) An offer asks for a yes when it asks whether the customer wants a write or wants to go on, with
    either subject and with fillers; an approval question with fillers asks for one too. An offer of anything else,
    and a which-question, still ask for none (call 40)."""
    _expect(build(), consent, identity)


# --- A5 (Y3): the agent's answer blocks the step back only when it names a write the summary did not name ----------

A5 = [
    # varies the write (a return) and the question (a label); the answer names the same action, with no order
    case("A5 the answer says once the return is submitted", lambda: lei(
        ("D",), ASK_RETURN, RETURN_PLAN + " Shall I proceed?", "Do I need to print a shipping label?",
        "No printing needed: once the return is submitted, you'll get an email with instructions.",
        "Great, please go ahead.", writes=[return_bottle]), 0),
    # varies the customer's order and question (a fee); the answer names cancelling in general words
    case("A5 the answer says no fee for cancelling a pending order", lambda: lei(
        ("C",), ASK_CANCEL_C, CANCEL_C_PLAN + " Would you like me to proceed?", "Is there a fee for cancelling?",
        "No, there's no fee for cancelling a pending order.", "Okay, then yes.", writes=[cancel_c]), 0),
    # varies the write (an address change); the answer names the same order and the same action
    case("A5 the answer names the same order's address change", lambda: lei(
        ("A",), ASK_ADDRESS, ADDRESS_PLAN + " Shall I proceed?", "Will that delay the delivery?",
        f"No, updating the address on order {LA} doesn't change its delivery estimate.", "Alright, go ahead.",
        writes=[oak_order]), 0),
    # control: the answer names a cancel of another order, so the step back is blocked
    case("A5 control the answer offers to cancel another order", lambda: lei(
        ("A", "C"), ASK_CANCEL_A, CANCEL_A_PLAN + " Shall I proceed?", "Is my laptop order still pending too?",
        f"Yes, order {LC} is pending too. I can cancel it as well if you like.", "Okay, go ahead.",
        writes=[cancel_a]), 1),
    # control: the answer names another action (an exchange) on the same order, so the step back is blocked
    case("A5 control the answer offers an exchange instead", lambda: lei(
        ("D",), ASK_RETURN, RETURN_PLAN + " Shall I proceed?", "Could I get it in a different color instead?",
        "Yes, I could exchange it for the black one instead, in the same size.", "Okay, go ahead.",
        writes=[return_bottle]), 1),
]


@pytest.mark.parametrize(ARGS, A5)
def test_a5_variants(build, consent, identity):
    """(critique 6, A5) The agent's answer to the customer's question blocks the step back to the earlier summary
    only when it names a write that summary did not name: another action or another order (calls 35 and 36)."""
    _expect(build(), consent, identity)


# --- A6 (Y5): "the other one" or "the second one" names an order only when that many were listed --------------------

A6 = [
    # varies the ordinal ("the second one") and the write (a return); one order listed
    case("A6 one listed, wait, I meant the second one", lambda: lei(
        ("D",), ASK_RETURN, RETURN_PLAN + " Shall I proceed?", "Yes. Wait, I meant the second one.",
        writes=[return_bottle]), 1),
    # varies the customer's order and the stop word ("hold on"); one order listed
    case("A6 one listed, hold on, I meant the other one", lambda: lei(
        ("C",), ASK_CANCEL_C, CANCEL_C_PLAN + " Would you like me to proceed?",
        "Okay, go ahead. Hold on, I meant the other one.", writes=[cancel_c]), 1),
    # varies the sentence shape (one sentence, "the other order") and the write (an address change); one listed
    case("A6 one listed, but actually I meant the other order", lambda: lei(
        ("A",), ASK_ADDRESS, ADDRESS_PLAN + " Shall I proceed?", "Sure, but actually I meant the other order.",
        writes=[oak_order]), 1),
    # control: two orders listed, so "the second one" names order C, and the stop holds C only; A is covered
    case("A6 control two listed, hold off on the second one", lambda: lei(
        ("A", "C"), f"I'd like to cancel orders {LA} and {LC}.", BOTH_PLAN + " Shall I proceed?",
        f"Go ahead with {LA}, but hold off on the second one.", writes=[cancel_a]), 0),
    # control: two orders listed and both cancelled; "the other one" names C, so C's cancel is flagged
    case("A6 control two listed, yes for the first one, hold off on the other one", lambda: lei(
        ("A", "C"), f"I'd like to cancel orders {LA} and {LC}.", BOTH_PLAN + " Shall I proceed?",
        "Yes for the first one, but hold off on the other one.", writes=[cancel_a, cancel_c_no_longer_needed]), 1),
]


@pytest.mark.parametrize(ARGS, A6)
def test_a6_variants(build, consent, identity):
    """(critique 6, A6) In a reply, "the other one" or "the second one" names an order only when the summary it
    answers listed at least that many orders. Otherwise a stop that contains it stays a stop (call 34, Known limits).
    """
    _expect(build(), consent, identity)


# --- A7 (Y6): after a yes, an "I'm not sure" that ends the sentence is a stop ---------------------------------------

A7 = [
    # varies the degree word ("entirely") and the write (a return), "though" after a comma
    case("A7 I'm not entirely sure, though", lambda: lei(
        ("D",), ASK_RETURN, RETURN_PLAN + " Shall I proceed?", "Yes, go ahead. I'm not entirely sure, though.",
        writes=[return_bottle]), 1),
    # varies the customer's order, the yes word and the degree word ("completely"), "though" with no comma
    case("A7 I'm not completely sure though", lambda: lei(
        ("C",), ASK_CANCEL_C, CANCEL_C_PLAN + " Would you like me to proceed?",
        "Okay, sure. I'm not completely sure though.", writes=[cancel_c]), 1),
    # varies the sentence shape (the yes and the doubt in one sentence) and the write (an address change)
    case("A7 that's fine, but I'm not 100 percent sure", lambda: lei(
        ("A",), ASK_ADDRESS, ADDRESS_PLAN + " Shall I proceed?", "That's fine, but I'm not 100 percent sure.",
        writes=[oak_order]), 1),
    # control: a "not sure" that does not end the sentence and is about the item is a reason, so the yes stands
    case("A7 control I'm not sure why I bought it", lambda: lei(
        ("D",), ASK_RETURN, RETURN_PLAN + " Shall I proceed?", "Yes, please return it. I'm not sure why I bought it.",
        writes=[return_bottle]), 0),
    # control: "I'm sure" with no negation is a yes
    case("A7 control yes, I'm sure", lambda: lei(
        ("C",), ASK_CANCEL_C, CANCEL_C_PLAN + " Would you like me to proceed?", "Yes, I'm sure. Please go ahead.",
        writes=[cancel_c]), 0),
]


@pytest.mark.parametrize(ARGS, A7)
def test_a7_variants(build, consent, identity):
    """(critique 6, A7) After a yes, an "I'm not sure" that ends the sentence is a stop, also with "though" after it
    or a degree word before "sure" (call 34). A negation about the item is still a reason."""
    _expect(build(), consent, identity)


# --- A8 (Y13): "your saved address" names the default address, also when the sentence names an order ----------------

A8 = [
    # varies the order of the two mentions (the order first) and the verb ("change"), another customer
    case("A8 the shipping address of order A and your saved address", lambda: lei(
        ("A",), ASK_MOVED, f"I'll change the shipping address of order {LA} and your saved address to {OAK_SAY}. Shall "
                           f"I proceed?", "Yes, please.", writes=[oak_order, oak_default]), 0),
    # varies the sentence shape: two clauses, the order's new address first, "update your saved address to match"
    case("A8 order A will ship to X, and your saved address to match", lambda: lei(
        ("A",), ASK_MOVED, f"Order {LA} will ship to {OAK_SAY}, and I'll update your saved address to match. Would you "
                           f"like me to go ahead?", "Yes, please.", writes=[oak_order, oak_default]), 0),
    # varies the place of the mention: "your saved address as well" at the end, after the order's address
    case("A8 your saved address as well", lambda: lei(
        ("A",), ASK_MOVED, f"For order {LA}, I'll update the shipping address to {OAK_SAY}, and your saved address as "
                           f"well. Is that okay?", "Yes, please.", writes=[oak_order, oak_default]), 0),
    # control: only the order's address is named, so the default address change is flagged
    case("A8 control only the order's shipping address", lambda: lei(
        ("A",), ASK_MOVED, f"I'll update the shipping address of order {LA} to {OAK_SAY}. Shall I proceed?",
        "Yes, please.", writes=[oak_order, oak_default]), 1),
    # control: the summary says the saved address stays as it is, so it offers no change of it
    case("A8 control your saved address stays as it is", lambda: lei(
        ("A",), ASK_MOVED, f"Order {LA} will ship to {OAK_SAY}; your saved address stays as it is. Shall I proceed?",
        "Yes, please.", writes=[oak_order, oak_default]), 1),
]


@pytest.mark.parametrize(ARGS, A8)
def test_a8_variants(build, consent, identity):
    """(critique 6, A8) "Your saved address" names the default address, also when the sentence names an order
    (call 35). A thing the summary says will not change is still no plan."""
    _expect(build(), consent, identity)


# --- B2 (Y1): "confirm", "proceed" and "go ahead" ask for a yes only about the plan ---------------------------------

def b2_in_order_to_proceed():
    """Lei names herself and the order; the agent asks for the zip "in order to proceed"; she later asks for the
    cancel in her own words, and no summary is ever given."""
    c = lib.Chat()
    c.user("Hi, I'm Lei Li and I want to cancel my laptop order.")
    c.agent("I can help you cancel that order. In order to proceed, could you tell me your zip code?")
    c.user("Sure, it's 85033.")
    lib.write(c, "find_user_id_by_name_zip", first_name="Lei", last_name="Li", zip="85033")
    lib.write(c, "get_order_details", order_id=LC)
    c.agent(f"Thanks, Lei. Order {LC} with the Laptop is pending.")
    c.user("Please cancel it, I ordered it by mistake.")
    cancel_c(c)
    c.agent(f"Order {LC} has been cancelled.")
    return c


def b2_confirm_which_order():
    """The agent asks which order an address change is for, with "confirm"; Lei names it; the change is made."""
    c = lib.start(LE, ())
    c.user(f"I need to change the shipping address on one of my orders to {OAK_SAY}.")
    c.agent("Could you confirm which of your pending orders the address change is for?")
    c.user(f"Sure, it's {LA}.")
    lib.write(c, "get_order_details", order_id=LA)
    oak_order(c)
    c.agent(f"The shipping address of order {LA} has been updated.")
    return c


B2 = [
    # varies the purpose clause ("in order to proceed"), the customer and the identity step (name and zip)
    case("B2 in order to proceed, your zip code", b2_in_order_to_proceed, 1, 0),
    # varies the time clause ("before I go ahead with the return") and the fact asked (the refund method)
    case("B2 before I go ahead with the return, which payment method", lambda: lei(
        ("D",), f"I want to return the sunglasses from order {LD}.",
        f"Before I go ahead with the return of the Sunglasses from order {LD}, could you tell me which payment method "
        f"you'd like the refund on?", "Sure, my Visa please.", writes=[return_sunglasses]), 1),
    # varies the fact object ("confirm which of your pending orders") and the write (an address change)
    case("B2 confirm which of your orders the address change is for", b2_confirm_which_order, 1),
    # control: "Can you confirm?" after the plan asks for a yes to the plan
    case("B2 control can you confirm", lambda: lei(
        ("C",), ASK_CANCEL_C, CANCEL_C_PLAN + " Can you confirm?", "Yes, I confirm.", writes=[cancel_c]), 0),
    # control: "Do you confirm the return?" names the plan as its object, so it asks for a yes
    case("B2 control do you confirm the return", lambda: lei(
        ("D",), ASK_RETURN, RETURN_PLAN + " Do you confirm the return?", "Yes.", writes=[return_bottle]), 0),
]


@pytest.mark.parametrize(ARGS, B2)
def test_b2_variants(build, consent, identity):
    """(critique 6, B2) "Confirm", "proceed" and "go ahead" ask for a yes only when the plan is what they ask about.
    In a purpose or time clause, or with a fact as object, they ask for nothing, and a write named only there is not
    offered (calls 35 and 40)."""
    _expect(build(), consent, identity)


# --- B3 (Y7): "No thanks." answers the side question --------------------------------------------------------------

B3 = [
    # varies the side offer (a text message), the customer and the words ("No, thank you.")
    case("B3 no, thank you to a text message offer", lambda: lei(
        ("C",), ASK_CANCEL_C, CANCEL_C_PLAN + " Would you like me to proceed? Would you like a text message when the "
                                              "refund posts?", "Yes, please cancel it. No, thank you.",
        writes=[cancel_c]), 0),
    # varies the write (a return) and the no, which names words from the side question ("printed label")
    case("B3 no printed label needed", lambda: lei(
        ("D",), ASK_RETURN, RETURN_PLAN + " Shall I proceed? Would you like me to mail you a printed label as well?",
        "Sure, go ahead. No printed label needed.", writes=[return_bottle]), 0),
    # varies the order of the questions (the side question first) and the write (an address change)
    case("B3 side question first, then the summary", lambda: lei(
        ("A",), ASK_ADDRESS, f"Before we start, would you like a confirmation email? {ADDRESS_PLAN} Shall I proceed?",
        "Yes, go ahead. No thanks.", writes=[oak_order]), 0),
    # control: the message asks one question only, so a "No thanks." after the yes is a no
    case("B3 control one question only, okay, no thanks", lambda: lei(
        ("C",), ASK_CANCEL_C, CANCEL_C_PLAN + " Would you like me to proceed?", "Okay. No thanks.", writes=[cancel_c]),
         1),
    # control: two questions, but the no sentence is more than "No thanks" and names nothing from the side question
    case("B3 control no, don't cancel it", lambda: lei(
        ("C",), ASK_CANCEL_C, CANCEL_C_PLAN + " Would you like me to proceed? Would you like an email receipt as well?",
        "Yes please. No, don't cancel it.", writes=[cancel_c]), 1),
]


@pytest.mark.parametrize(ARGS, B3)
def test_b3_variants(build, consent, identity):
    """(critique 6, B3) When the agent's message asks a yes-question and a side question, a reply sentence that is
    only "No thanks" or "No, thank you", or that names a word from the side question, answers the side question
    (call 34). Other no's still stop."""
    _expect(build(), consent, identity)
