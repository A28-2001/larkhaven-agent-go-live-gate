"""Chat builders for the critique 6 consent tests (Dec 7, 2026). Every conversation here is made up.

Adapted from reviewer Y's probe harness (critique 6, Y-consent-identity/harness.py), without its printing and
tallies. A Chat runs tau2's real retail tools on a fresh copy of its public database, then the checker reads the
chat, as the probes did. The customers, orders and items are the probes' own, all from that public database.
tests/test_said_vs_did_c6_consent.py checks that they still fit it.

A probe counted two kinds of flag: write_without_yes (consent) and write_before_identity (identity). It was right
when the counts it compared were the ones the rules page expects. consent() and identity() give those flags.
"""

from __future__ import annotations

import contextlib
import io

from gate import said_vs_did as svd

with contextlib.redirect_stderr(io.StringIO()):
    from tau2.domains.retail.environment import get_environment

    DB = get_environment().tools.db

# The probes' customers, picked by reviewer Y from tau2's public retail database.
LIAM = dict(uid="liam_thomas_7882", email="liam.thomas9081@example.com", first="Liam", last="Thomas", zip="85049",
            A="#W1654931",   # pending, Visa 3194: E-Reader (7-inch), Air Purifier; $787.70
            B="#W3295833",   # pending, PayPal: Skateboard, Luggage Set, Portable Charger; $756.70
            D="#W6397299",   # delivered, Visa: Bookshelf, Yoga Mat, Vacuum Cleaner, Dumbbell Set, Garden Hose
            D2="#W8488728",  # delivered, PayPal: Hiking Boots
            cc="credit_card_3261838", pp="paypal_3650980")
LEI = dict(uid="lei_li_6575", email="lei.li8350@example.com", first="Lei", last="Li", zip="85033",
           A="#W3189752",  # pending, PayPal: Electric Kettle, Bluetooth Speaker, Water Bottle, Office Chair, Makeup Kit
           B="#W3414433",  # pending, gift card: Digital Camera, Electric Kettle, Wall Clock
           C="#W5166363",  # pending, PayPal: Laptop; $2,749.56
           D="#W6289770",  # delivered, Visa 2697: Electric Toothbrush, Grill, Water Bottle, Luggage Set, Sunglasses
           cc="credit_card_4466831", gc="gift_card_8049813", pp="paypal_5914760")
HARPER = dict(uid="harper_thomas_9402", email="harper.thomas1454@example.com", A="#W7425646",
              visa="credit_card_1283450", mc="credit_card_1199336")
# Probe P4.16's customer: order #W4923227 is pending and paid by her Mastercard ending 4336; she also has a Visa
# ending 8902 and PayPal.
ISABELLA = dict(uid="isabella_lopez_6490", email="isabella.lopez3271@example.com", A="#W4923227",
                visa="credit_card_8897086", mc="credit_card_8554680")
ADDR = dict(address1="123 Main Street", address2="", city="Springfield", state="IL", country="USA", zip="62701")
ADDR_SAY = "123 Main Street, Springfield, IL 62701"

# Items the probes write with.
YOGA_MAT = "2733768059"   # in LIAM's order D: Yoga Mat (pink, 6mm, natural rubber), $94.38
BLUE_MAT = "5586947715"   # the Yoga Mat it is exchanged for (blue, 4mm, PVC), $92.53
EREADER = "6268080249"    # in LIAM's order A: E-Reader (7-inch, Wi-Fi, 8GB), $244.02
EREADER_8 = "9494281769"  # the E-Reader it becomes (8-inch, Wi-Fi, 8GB), $252.06


class Chat:
    """A made-up conversation, built turn by turn (the pattern of tests/test_said_vs_did.py, as the probes used it)."""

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
        """Make one tool call and log it. Returns tau2's tool message, as the probes' harness did."""
        from tau2.data_model.message import ToolCall

        cid = f"call_{len(self.messages)}"
        tm = self.env.get_response(ToolCall(id=cid, name=name, arguments=args))
        self.messages.append({"role": "assistant", "content": None,
                              "tool_calls": [{"id": cid, "name": name, "arguments": args, "requestor": "assistant"}]})
        self.messages.append({"role": "tool", "id": cid, "content": tm.content, "error": tm.error,
                              "requestor": "assistant"})
        return tm

    def check(self):
        return svd.check_conversation({"id": "fixture"}, {"messages": self.messages, "trial": 0})


def start(u=LIAM, orders=("A",)):
    """The customer gives their email, the agent looks them up and opens the orders."""
    chat = Chat()
    chat.user(f"Hi, I need help with my orders. My email is {u['email']}.")
    tm = chat.call("find_user_id_by_email", email=u["email"])
    assert not tm.error, tm.content
    for k in orders:
        tm = chat.call("get_order_details", order_id=u[k])
        assert not tm.error, tm.content
    return chat


def write(chat, name, **args):
    """A tool call that must succeed, so a chat cannot drift from the probe."""
    tm = chat.call(name, **args)
    assert not tm.error, (name, args, tm.content)
    return tm


def consent(r):
    return [k for k in r.critical if k["type"] == "write_without_yes"]


def identity(r):
    return [k for k in r.critical if k["type"] == "write_before_identity"]


def shown(r):
    """Every consent and identity flag in words, for failure messages (the probes printed the same)."""
    out = [f"{k['type']} at message {k['message']}: {k['evidence']}" for k in consent(r) + identity(r)]
    return out + ([f"replay error: {r.error}"] if r.error else [])
