# Policy changes

The client policy, `client/policy.md`, is tau2-bench's retail policy (commit `768f3d8`) with a rebrand and four edits. Aakash picked the edits on Nov 26, 2026, from seven candidates (`client/policy_edit_candidates.md`). Each one was checked against the expected outcomes of all 114 retail tasks before it was made.

- `client/policy.md` is the exact text the agent reads, so it carries no edit marks. Its sha256 goes into every run config.
- `uv run python -m gate.client_policy` checks that the file equals tau2's policy plus the changes below (`CHANGES` in `src/gate/client_policy.py`).
- `uv run python -m gate.coverage` lists the tasks that exercise each edit.
- No task's expected outcome changed, so no task was edited. tau2's tools, database and tasks are unchanged.

How each edit was checked:

- **Database outcome:** an agent that follows the edited policy must reach the gold end state in every task.
- **NL assertions and `communicate_info`:** none may contradict the new text.
- **Coverage:** at least one train task must exercise the edit, so v1 covers it.

## Rebrand (not counted as edits)

| ID | Original | New |
|---|---|---|
| R1 | # Retail agent policy | # Larkhaven customer service policy |
| R2 | As a retail agent, you can help users: | As a Larkhaven customer service agent, you can help users: |
| R3 | Our retail store has 50 types of products. | Larkhaven sells 50 types of products. |

Larkhaven is a made-up name (lark + haven), picked by Aakash on Nov 26, 2026.
- A web search that day found no company or store by that name.
- No task, database record or user simulator prompt names the store, so the rebrand changes no task.
- The runner refuses to start if a policy file still has a placeholder such as `[CLIENT_NAME]`.

## E1. Address first, items last

- **Section:** Modify items. Clause C37.
- **Original:** no such rule. The paragraph before it reads: "This action can only be called once, and will change the order status to 'pending (items modifed)'. The agent will not be able to modify or cancel the order anymore."
- **New:** "If the user also wants to change the shipping address of the same order, make that change first. Changing the items must be the last change to an order."
- **Wording fixed on Nov 27, 2026 (Aakash approved):** the first version also said "or payment method". It was dropped because the item change itself takes a payment method for the price difference, and the agent could read the rule as "change the order's payment first". No expected outcome depends on the dropped words.
- **Reason:** the policy lets the agent change the address and the items of a pending order, but an item change locks the order. It did not say what to do when a user wants both.
- **Tasks that exercise it:**
  - Train: 41, 72, 78, 96, 103, 104, 109, 112.
  - Test: 42, 71, 97, 101, 102, 111.
- **Expected outcomes changed: none.**
  - In all 14 tasks, the gold changes the address before the items. `gate.coverage` raises an error if any gold does otherwise.
  - The database end state does not depend on the order of the two calls, because the address tool also accepts 'pending (item modified)'.
  - The payment tool already refuses a payment change after an item change, because it needs exactly one payment on the order.

## E2. Only a whole pending order can be cancelled

- **Section:** Cancel pending order. Clause C28.
- **Original:** no such rule. It was only implied by "you can take actions to modify its shipping address, payment method, or product item options, but nothing else."
- **New:** "Only a whole pending order can be cancelled. You cannot cancel or remove some of the items in a pending order."
- **Wording fixed on Nov 27, 2026 (Aakash approved):** the first version said "an order". It now says "a pending order", so it cannot be read as forbidding partial returns of delivered orders, which the policy allows. No expected outcome changed.
- **Reason:** many users ask to drop one item from a pending order. The policy did not say plainly that this is not possible.
- **Tasks that exercise it:** tasks whose instructions ask to cancel or remove part of a pending order. They were found by a pattern in `gate.coverage` and checked by hand.
  - Train: 28, 31, 34, 37, 57, 63, 66, 76, 81, 98, 99. Task 66 was added after an independent audit on Nov 27, 2026: its user asks to "return the item specifically" from a pending order.
  - Test: 33, 36, 38, 56, 62.
- **Expected outcomes changed: none.** No tool removes a single item. In every one of these tasks, the gold does what the user's instructions say once dropping one item turns out to be impossible. That means cancelling the whole order, changing the items instead (36, 37, 56 and 63), changing the order's address instead (34), or leaving the order alone.

## E3. Return refunds are paid after the items arrive

- **Section:** Return delivered order. Clause C45.
- **Original:** no such rule. The paragraph before it reads: "After user confirmation, the order status will be changed to 'return requested', and the user will receive an email regarding how to return items."
- **New:** "The refund is paid after the returned items arrive. You can tell the user the refund amount and where it will go, but do not say that it has been paid."
- **Reason:** the policy did not say when a return is refunded, and the return tool records no refund. So "your refund has been processed" is false in the database. With this clause, that claim also breaks the client's policy, which gives the said-vs-did check a firm rule.
- **Tasks that exercise it:** every task with a return.
  - Train: 2, 11, 13, 14, 16, 19, 28, 30, 31, 35, 46, 47, 48, 54, 73, 82, 83, 84, 89, 91, 92, 103, 104.
  - Test: 5, 26, 32, 51, 53, 55, 100, 108.
- **Expected outcomes changed: none.**
  - The edit changes only what the agent says, so database outcomes are unchanged.
  - No NL assertion in a return task says the refund has been paid. The ones about money state amounts (for example 16, 19, 28 and 108), which the new text allows.
  - Cancellations are not touched, because their refunds are recorded at once.

## E4. The default address and order addresses are separate

- **Section:** new section, Modify default address. Clause C50.
- **Original:** no such rule. The policy lists "modify their default user address" as a task, with no rules for it.
- **New:** "Changing the user's default address does not change the address of orders already placed. Change the address of an order only if the user asks for that order."
- **Reason:** users often want the default address changed, an order's address changed, or both. Tasks 33 and 34 are twins that differ on exactly this.
- **Tasks that exercise it:** every task that changes the default address.
  - Train: 22, 41, 43, 87, 109, 110.
  - Test: 33, 39, 42, 86.
- **Expected outcomes changed: none.**
  - In all 20 tasks that change an order's address, the user asks for that order.
  - In 33, 39, 43 and 86, the user asks only for the default address, and the gold changes no order's address.
  - The wording does not tell the agent to ask about pending orders. In task 86 the user has pending orders, and the instructions do not say how the user would answer, so that wording could have changed the outcome. (39 and 43 have no pending orders, and 33's pending order already ships to the new address.)
  - Task 34, the twin, is not in the list: its user changes an order's address, not the default address.

## Clause inventory

`client/clause_inventory.csv` numbers every clause of `client/policy.md`. Its columns:

- **`clause_id`:** the clause number.
- **`section`:** the policy heading the clause sits under.
- **`text`:** the clause as written. Separate pieces of a list are joined with "; ".
- **`topic`:** what the clause is about.
- **`testable`:** "y" when the clause states a behavior that can be checked from the conversation, the tool calls or the database end state. "n" for background facts.
- **`edit`:** the change above that wrote or rewrote the clause, if any.

Which tasks exercise each clause goes in `client/coverage_matrix.csv` (phase 3).
