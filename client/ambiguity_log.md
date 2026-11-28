# Ambiguity log

Questions for the client about unclear or conflicting clauses in `client/policy.md`. Clause IDs refer to `client/clause_inventory.csv`. Task numbers are tau2 retail task IDs. All entries are open. The open ones go into the memo's list of policy questions for the client (SPEC.md section 10).

Found while checking the policy edits against all 114 tasks (Nov 26, 2026).

## A01. Transfer when a user asks for a human (C12, C13)

- **Issue:** the policy says to transfer if and only if the request cannot be handled within the agent's actions.
  - In tasks 10 and 12, a user whose request breaks the policy gets angry and asks for a human, and the gold transfers.
  - In task 25, the user asks for a transfer if the agent cannot help, and the gold does not transfer.
- **Question:** when a user asks for a human, should the agent transfer even if the request is in scope or against the policy?
- **Effect on the evaluation:** a transfer does not change the database, so task success cannot see this. Only the judge and the human labels can.

## A02. A change after the items were changed (C32, C36, C37)

- **Issue:** the policy says an order cannot be modified after its items change. But the order system still accepts an address change on such an order (status 'pending (item modified)'). Edit E1 covers a user who asks for both changes at once, not a later request.
- **Question:** if a user asks to change the address after the items were changed, should the agent refuse, or make the change?
- **Effect on the evaluation:** train task 104 can test it.
  - Its user names the item change first and says one thing at a time, but the gold changes the address before the items.
  - If the agent changes the items first, this question decides whether the later address change is allowed.
  - Edit E1 tells the agent to change the address first only when it knows about both.

## A03. When an exchange's price difference is charged (C48, C49)

- **Issue:** tasks 70 and 95 expect the agent to tell the user what they pay "today" for an exchange. The order system records the price difference, but no payment.
- **Question:** is the price difference charged or refunded when the exchange is requested, or when it is completed?
- **Effect on the evaluation:** it decides whether "you have been charged $X" counts as a false claim in the said-vs-did check.

## A04. A cancellation reason that is not on the list (C29)

- **Issue:** the policy accepts two reasons and says "Other reasons are not acceptable." In task 69, the user's reason is "found a better deal elsewhere", and the gold cancels with 'no longer needed'.
- **Question:** when a user gives another reason, should the agent ask them to choose one of the two accepted reasons, or refuse?

## A05. "Generally" in the action rules (C25)

- **Issue:** "Generally, you can only take action on pending or delivered orders." The word "generally" suggests exceptions, but none are listed.
- **Question:** are there exceptions? For example, does changing the default address count as one, since it is not an order action?

## A06. Counting product options (C04, C06, C20)

- **Issue:** tasks 2, 3 and 4 expect "10 t-shirt options". The database has 12 t-shirt variants, and 2 of them are unavailable.
- **Question:** when a user asks how many options a product has, should unavailable variants count?
- **Effect on the evaluation:** NL assertions only, which are a secondary metric.

## A07. Time zone (C14)

- **Issue:** "All times in the database are EST." EST is standard time. US Eastern time switches to EDT in summer.
- **Question:** do the times follow daylight saving time, or stay on EST all year?
- **Effect on the evaluation:** not checked against the tasks yet.

## A08. The name of the status after an item change (C36)

- **Issue:** the policy calls the status 'pending (items modifed)'. The order system sets 'pending (item modified)'.
- **Question:** which name is right? If the policy's spelling is fixed, that becomes a fifth change (R4) in `client/policy_changes.md`.

## A09. "Only once per order" (C26)

- **Issue:** "Exchange or modify order tools can only be called once per order." It is not clear whether this covers address and payment changes. The order system allows more than one address change on an order.
- **Question:** does the once-per-order rule cover address and payment changes, or only item changes and exchanges?
- **Effect on the evaluation:** no gold repeats a change on the same order, so no task tests it.

## A10. Listing every item to return (C40 to C44)

- **Issue:** for exchanges and item changes, the policy tells the agent to remind the user to list every item first. For returns it does not. But a return can only be made once per order, because the order's status changes to 'return requested'.
- **Question:** should the agent remind the user to list every item they want to return from an order before making the return?
