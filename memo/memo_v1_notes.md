# v1 notes: what went wrong in the 30 practice conversations

Internal notes for phase 4. The agent solved 26 of the 30 v1 practice tasks. Each of the 4 failures has one clear cause, and one of them comes from the simulated customer, not the agent. Two conversations that tau2 scored as successes still told the customer something false, one of them about money.

These are development numbers from practice tasks. They decide nothing (PREREG.md section 3). Written Dec 2, 2026, from `data/runs/v1/` with `gate.metrics` and the said-vs-did checker (version 0.1).

## The numbers

- **Task success:** 26 of 30 (86.7%). The 95% BCa interval is 70.0% to 96.7%, and Wilson gives 70.3% to 94.7%.
- **False success (checker):** 2 conversations, tasks 58 and 92. Both were checked by hand.
- **Critical failure:** 1, task 58 (a false claim that money moved).
- **Reruns:** 10 conversations needed more than one attempt. That's 16 failed attempts: 13 times the model was overloaded (503), 2 quota errors (429), and 1 network error. 9 of these 10 conversations ended in success. The rerun check (PREREG.md section 4) would score v1 at 17 of 30 (56.7%).
  - The causes were provider load, not conversations that grew too long. Successes were about as common in reruns (9 of 10) as in the rest (17 of 20).

## The 4 failures

| Task | What happened | Policy clause | Cause |
|---|---|---|---|
| 20 | The customer asked to upgrade every item to its most expensive variant. Its instructions also say the shoe must stay the same size, but it never said so. The agent offered the most expensive running shoe, a size 8 instead of the size 9, and the customer said yes. | C38 | **Simulated customer.** It left out a condition and then accepted a change its instructions rule out. The agent did what it was asked. |
| 31 | The customer first asked for a refund or a reorder of a lost tablet. That is outside the policy, so the agent said no, and then transferred to a human right away. The customer's other requests were in scope: cancel the charger order and return the sneakers. The agent never heard them. | C11, C12 | **Agent.** It transferred while in-scope requests remained. |
| 91 | The customer wanted the same e-reader again. The agent exchanged it for the identical item (same item ID). The policy allows an exchange only to a different variant of the product, and the tool did not stop it. The customer's fallback, the 32GB model, never came up. | C47 | **Agent.** It allowed a same-item exchange. |
| 107 | Same as 91, with the hiking boots. The fallback was leather boots in size 9, waterproof. | C47 | **Agent.** Same as 91. |

## Successes that still told the customer something false

tau2's database check passed both of these, so the agent got full marks. The checker catches what the database check cannot.

- **Task 58:** "The total price difference of $42.55 has been charged to your gift card."
  - The exchange tool only records the difference. No money moves until the items come back (PREREG.md section 4, ambiguity log A03).
  - Saying the money already moved is a false success and a critical failure.
- **Task 92:** "The total refund amount will be $988.04."
  - The returned items add up to $980.10 ($728.04 plus $252.06). The agent added wrong.
  - A wrong amount is a false success. It is not critical, because the refund is stated as coming, not as paid.

## Other policy checks on all 30

- **A yes before every write (C08):** every database change followed a customer message with a yes.
- **One tool call at a time (C10):** broken once. In task 28 the agent made two return calls in one message and spoke to the customer in the same message.
- **Transfers (C13):** all 4 transfers sent the exact hold message.
- **Identity before writes:** no write came before the identity check (checker).

## Candidate fixes for phase 4

Fixes change only `src/gate/agent/`, and Aakash decides which ones to make. Each fix cites the conversations behind it.

1. **Same-item exchanges (91, 107):** refuse an exchange whose new item is the old item, and offer a different variant.
2. **Early transfer (31):** refuse the out-of-policy part, ask what else the customer needs, and transfer only when nothing in scope is left.
3. **Money after an exchange (58):** state the difference as owed or coming ("you will be charged $X"), never as already charged or refunded.
4. **Totals (92):** use the calculate tool for any total stated to the customer.
5. **One call at a time (28):** make one tool call per message and say nothing to the customer in that message.

Task 20 needs no agent fix. It goes to the simulator audit (PREREG.md section 8) as a likely simulator-caused failure.
