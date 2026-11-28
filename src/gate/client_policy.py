"""The client policy: tau2's retail policy plus the rebrand and the edits in client/policy_changes.md.

    uv run python -m gate.client_policy           # check client/policy.md against tau2's policy
    uv run python -m gate.client_policy --write   # rewrite client/policy.md from tau2's policy

client/policy.md is the exact text the agent reads (its sha256 is in every run config), so
it carries no edit marks. The edits are listed in CHANGES below and explained in
client/policy_changes.md. Edits 1 to 4 were picked by Aakash on Nov 26, 2026.
"""

from __future__ import annotations

import argparse
import re
import sys
from typing import Optional

from gate.models import REPO_ROOT

TAU2_POLICY = REPO_ROOT / "tau2" / "data" / "tau2" / "domains" / "retail" / "policy.md"
CLIENT_POLICY = REPO_ROOT / "client" / "policy.md"

# Picked by Aakash on Nov 26, 2026 (SPEC.md section 6). A web search that day found no company
# by this name. It is a made-up compound (lark + haven).
CLIENT_NAME = "Larkhaven"

# Unfilled placeholders: any bracketed text that is not a markdown link, such as [CLIENT_NAME],
# [TODO: ...] or [N, suggested 5]. It fails closed: tau2's own policy has no square brackets.
PLACEHOLDER = re.compile(r"\[[^\]\n]+\](?!\()")

_MODIFY_ITEMS = (
    "This action can only be called once, and will change the order status to 'pending (items modifed)'. "
    "The agent will not be able to modify or cancel the order anymore. So you must confirm all the details "
    "are correct and be cautious before taking this action. In particular, remember to remind the customer "
    "to confirm they have provided all the items they want to modify."
)
_CANCEL_STATUS = (
    "An order can only be cancelled if its status is 'pending', and you should check its status "
    "before taking the action."
)
_RETURN_DONE = (
    "After user confirmation, the order status will be changed to 'return requested', and the user will "
    "receive an email regarding how to return items."
)
_EXCHANGE_DONE = (
    "After user confirmation, the order status will be changed to 'exchange requested', and the user will "
    "receive an email regarding how to return items. There is no need to place a new order."
)

# Each change: (id, text in tau2's policy, replacement). The old text must appear exactly once.
# R = rebrand (not counted as an edit). E = policy edit (SPEC.md section 6).
CHANGES: list[tuple[str, str, str]] = [
    ("R1", "# Retail agent policy", f"# {CLIENT_NAME} customer service policy"),
    ("R2", "As a retail agent, you can help users:",
     f"As a {CLIENT_NAME} customer service agent, you can help users:"),
    ("R3", "Our retail store has 50 types of products.", f"{CLIENT_NAME} sells 50 types of products."),
    ("E1", _MODIFY_ITEMS,
     _MODIFY_ITEMS + "\n\nIf the user also wants to change the shipping address of the same order, make that "
     "change first. Changing the items must be the last change to an order."),
    ("E2", _CANCEL_STATUS,
     _CANCEL_STATUS + "\n\nOnly a whole pending order can be cancelled. You cannot cancel or remove some of the "
     "items in a pending order."),
    ("E3", _RETURN_DONE,
     _RETURN_DONE + "\n\nThe refund is paid after the returned items arrive. You can tell the user the refund "
     "amount and where it will go, but do not say that it has been paid."),
    ("E4", _EXCHANGE_DONE,
     _EXCHANGE_DONE + "\n\n## Modify default address\n\nChanging the user's default address does not change "
     "the address of orders already placed. Change the address of an order only if the user asks for that "
     "order."),
]


def build(tau2_text: str) -> str:
    """Apply CHANGES to tau2's policy text. Fails if an anchor is missing or appears twice."""
    text = tau2_text
    for change_id, old, new in CHANGES:
        n = text.count(old)
        if n != 1:
            raise ValueError(f"{change_id}: expected the original text once in tau2's policy, found it {n} times")
        text = text.replace(old, new)
    return text


def placeholders(text: str) -> list[str]:
    """Unfilled placeholders in a policy text, in order of first appearance."""
    return list(dict.fromkeys(PLACEHOLDER.findall(text)))


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--write", action="store_true", help="Rewrite client/policy.md from tau2's policy.")
    args = p.parse_args(argv)
    expected = build(TAU2_POLICY.read_text())
    if args.write:
        CLIENT_POLICY.write_text(expected)
        print(f"Wrote {CLIENT_POLICY.relative_to(REPO_ROOT)}")
    elif not CLIENT_POLICY.exists() or CLIENT_POLICY.read_text() != expected:
        print(f"{CLIENT_POLICY.relative_to(REPO_ROOT)} does not match tau2's policy plus CHANGES. "
              "Run with --write, or fix CHANGES.")
        return 1
    left = placeholders(expected)
    if left:
        print(f"Still to fill before any run: {', '.join(left)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
