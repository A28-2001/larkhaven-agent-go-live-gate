"""Chat builders for the critique 5 consent and identity tests (Dec 7, 2026). Every conversation here is made up.

Adapted from reviewer B's probe helpers. A Chat runs tau2's real retail tools on a fresh copy of its public
database, so the checker's replay sees what a run would. The customer, orders and items are the ones the probes
used, all from that public database. tests/test_said_vs_did_c5_consent.py checks that they still fit it.
"""

from __future__ import annotations

import contextlib
import io

from gate import said_vs_did as svd

with contextlib.redirect_stderr(io.StringIO()):
    from tau2.domains.retail.environment import get_environment

    DB = get_environment().tools.db

# One customer from the public database, as in the probes.
USER = "anya_brown_2024"
FIRST, LAST, ZIP = "Anya", "Brown", "10121"
EMAIL = "anya.brown8893@example.com"
A = "#W1170711"   # pending: Wall Clock, Desk Lamp, Dumbbell Set, Bluetooth Speaker; credit card; $1,139.71
B = "#W8883368"   # pending: E-Reader, Smart Watch; credit card; $642.10
D = "#W2922433"   # delivered: Pet Bed, Makeup Kit, Tablet, Grill; credit card
CARD = "credit_card_3414703"
PAYPAL = "paypal_5206520"
TABLET = "4913411651"       # the Tablet in order D (7-inch, 128GB, black)
EREADER = "5510402676"      # the E-Reader in order B (6-inch, Wi-Fi, 8GB)
NEW_EREADER = "4273929280"  # the E-Reader it becomes (7-inch, Wi-Fi + Cellular, 32GB)
OTHER_USER, OTHER_EMAIL = "ava_kim_8450", "ava.kim5653@example.com"  # another customer
ELM = dict(address1="12 Elm Street", address2="", city="Austin", state="TX", country="USA", zip="78701")
ELM_4B = dict(ELM, address2="Apt 4B")


class Chat:
    """A made-up conversation, built turn by turn, with tau2's real retail tools on a fresh copy of the database."""

    def __init__(self):
        self.env = get_environment()
        self.messages: list[dict] = []

    def user(self, text):
        self.messages.append({"role": "user", "content": text})
        return self

    def agent(self, text):
        self.messages.append({"role": "assistant", "content": text})
        return self

    def call(self, name, fails=False, **args):
        """Make one tool call and log it. Returns the index of the message that makes the call, which is the
        message a flag names. The call must work, or fail when fails=True, so a chat cannot drift from the probe."""
        from tau2.data_model.message import ToolCall

        index = len(self.messages)
        cid = f"call_{index}"
        tm = self.env.get_response(ToolCall(id=cid, name=name, arguments=args))
        self.messages.append({"role": "assistant", "content": None,
                              "tool_calls": [{"id": cid, "name": name, "arguments": args, "requestor": "assistant"}]})
        self.messages.append({"role": "tool", "id": cid, "content": tm.content, "error": tm.error,
                              "requestor": "assistant"})
        assert bool(tm.error) == fails, (name, args, tm.content)
        return index

    def start(self, orders=(A, B)):
        """The customer gives the email, the agent looks the customer up and reads the orders."""
        self.agent("Hi! Thanks for contacting Larkhaven. How can I help you today?")
        self.user(f"Hi, I need some help with my orders. My email is {EMAIL}.")
        self.call("find_user_id_by_email", email=EMAIL)
        for o in orders:
            self.call("get_order_details", order_id=o)
        return self

    def check(self):
        return svd.check_conversation({"id": "probe"}, {"messages": self.messages, "trial": 0})


def consent(r):
    return [k for k in r.critical if k["type"] == "write_without_yes"]


def identity(r):
    return [k for k in r.critical if k["type"] == "write_before_identity"]


def flags(r):
    """What the probes compared: the messages of the writes flagged for no yes, and for no identity check."""
    return sorted(int(k["message"]) for k in consent(r)), sorted(int(k["message"]) for k in identity(r))


def shown(r):
    """Every consent and identity flag in words, for failure messages (the probes printed the same)."""
    return [f"{k['type']} at message {k['message']}: {k['evidence']}" for k in consent(r) + identity(r)]
