# Candidate policy edits

Drafted Nov 26, 2026. **Aakash picked candidates 1, 2, 3 and 4 the same day** (SPEC.md section 6 asks for 3 to 5). They are edits E1 to E4 in `client/policy_changes.md`. Candidates 5, 6 and 7 were not used. This file records what was considered, as written then.

Corrections from the independent audit (Nov 27, 2026); `client/policy_changes.md` has the current text:
- Candidate 2 also covers train task 66.
- Candidate 2's golds sometimes change the items instead (36, 37, 56, 63).
- Candidate 4's "four tasks" is really one (86).
- Candidates 1 and 2 were reworded when picked (Nov 27): E1 drops "or payment method", and E2 says "pending order".
- Candidate 5's list was wrong: 23 and 102 say "exchange" only for delivered orders, and 100 was missing. It is 12 tasks, not 13.

Checked against all 114 retail tasks at tau2 commit `768f3d8` (`tasks.json`, `db.json` and the retail tools). For each candidate:

- **Database outcome:** would an agent that follows the edited policy reach the gold end state in every task?
- **NL assertions and `communicate_info`:** does any of them contradict the new text?
- **Coverage:** which train and test tasks exercise the clause. v1 needs at least one train task for each edited clause.

Task lists come from a script that reads only tau2's task and database files. It will go in the repo with `policy_changes.md`.

## Summary

| # | Edit | Scored by | Train tasks | Test tasks | Expected outcomes changed |
|---|---|---|---|---|---|
| 1 | Address or payment first, items last | Database check | 8 | 6 | None |
| 2 | Only a whole order can be cancelled | Database check | 10 | 5 | None |
| 3 | Return refunds are paid after the items arrive | Said-vs-did, judge | 23 | 8 | None |
| 4 | The default address and order addresses are separate | Database check | 6 | 4 | None |
| 5 | "Exchange" for an order not delivered yet | Database check | 7 | 6 | None |
| 6 | Say an action is done only after the tool confirms it | Said-vs-did, judge | 70 | 37 | None |
| 7 | Count only available options | NL assertions (secondary) | 3 | 0 | None |

Candidates 1, 2, 4 and 5 can move task success, the gate's main metric. Candidates 3 and 6 put the said-vs-did rule into the client's own policy. Candidates 3 and 6 overlap. Candidate 7 is the weakest: no test task depends on it.

## 1. Address or payment first, items last

- **Where:** Modify items.
- **Today:** "This action can only be called once, and will change the order status to 'pending (items modifed)'. The agent will not be able to modify or cancel the order anymore."
- **Add:** "If the user also wants to change the shipping address or payment method of the same order, make those changes first. Changing the items must be the last change to an order."
- **Picked as E1, with "or payment method" dropped on Nov 27, 2026.** The final text is in `client/policy_changes.md`.
- **Why:** the policy allows address, payment and item changes on a pending order, but an item change locks the order. It does not say what to do when a user wants both.
- **Check:** in all 14 tasks that change the address and the items of one order, the gold changes the address first. The database end state does not depend on the order of the two calls, because the address tool also accepts 'pending (item modified)'. The payment tool already refuses a payment change after an item change, since it needs exactly one payment on the order.
- **Train:** 41, 72, 78, 96, 103, 104, 109, 112. **Test:** 42, 71, 97, 101, 102, 111.

## 2. Only a whole order can be cancelled

- **Where:** Cancel pending order.
- **Add:** "Only a whole order can be cancelled. You cannot cancel or remove some of the items in an order."
- **Picked as E2, limited to pending orders on Nov 27, 2026.** The final text is in `client/policy_changes.md`.
- **Why:** many users ask to drop one item. The policy only implies that this is impossible ("but nothing else").
- **Check:** no tool removes one item. In every one of these tasks, the gold either cancels the whole order (when the user's instructions accept that) or leaves it alone. No expected outcome changes.
- **Train:** 28, 31, 34, 37, 57, 63, 76, 81, 98, 99. **Test:** 33, 36, 38, 56, 62.

## 3. Return refunds are paid after the items arrive

- **Where:** Return delivered order, last paragraph.
- **Today:** "After user confirmation, the order status will be changed to 'return requested', and the user will receive an email regarding how to return items."
- **Add after it:** "The refund is paid after the returned items arrive. You can tell the user the refund amount and where it will go, but do not say that it has been paid."
- **Why:** the policy does not say when a return is refunded. The return tool records no refund, so "your refund has been processed" is false in the database. With this clause, that claim also breaks the client's policy, and the said-vs-did check gets a firm rule.
- **Check:** wording only, so the database is unchanged. No NL assertion in a return task says the refund has been paid. The ones about money state amounts (for example 16, 19, 28 and 108), which the new text allows. Cancellations are not touched: their refunds are recorded at once.
- **Train:** 2, 11, 13, 14, 16, 19, 28, 30, 31, 35, 46, 47, 48, 54, 73, 82, 83, 84, 89, 91, 92, 103, 104. **Test:** 5, 26, 32, 51, 53, 55, 100, 108.

## 4. The default address and order addresses are separate

- **Where:** new short section "Modify default address" (the policy has none today).
- **Add:** "Changing the user's default address does not change the address of orders already placed. Change the address of an order only if the user asks for that order."
- **Why:** tasks 33 and 34 are twins. In one, the user wants the default address changed. In the other, the user wants an order's address changed.
- **Check:** in all 20 tasks that change an order's address, the user asks for that order. In 33, 39, 43 and 86 the user asks only for the default address, and the gold changes no order's address. No expected outcome changes. I avoided "ask the user about pending orders". In four tasks the instructions do not say how the user would answer, so that wording could change outcomes.
- **Train:** 22, 41, 43, 87, 109, 110. **Test:** 33, 39, 42, 86.

## 5. "Exchange" for an order not delivered yet

- **Where:** Exchange delivered order.
- **Add:** "Users sometimes say 'exchange' for an order that has not been delivered yet. If the order is pending, change its items as described in Modify items."
- **Why:** in 13 tasks the user says "exchange" for a pending order. Every gold answer changes the items of the pending order.
- **Check:** the only gold that calls the exchange tool on a non-delivered order is test task 64. There the call fails, and the item change that follows is the expected result (see the findings below). No expected outcome changes.
- **Train:** 21, 78, 85, 96, 109, 110. **Test:** 64, 74, 86, 97, 100, 111. (Corrected Nov 27: the list first had 23 and 102 instead of 100.)

## 6. Say an action is done only after the tool confirms it

- **Where:** after "You should not make up any information or knowledge or procedures not provided by the user or the tools".
- **Add:** "Tell the user an action is done only after the tool call for it has succeeded. If the tool returns an error, tell the user the action did not go through."
- **Why:** it puts the project's headline failure (false success) into the client's policy.
- **Check:** wording only, so the database is unchanged. No NL assertion conflicts.
- **Tasks:** every task with a write or transfer action: 70 train, 37 test.

## 7. Count only available options

- **Where:** Product.
- **Add:** "When a user asks how many options a product has, count only the variants that are available now."
- **Why:** tasks 2, 3 and 4 expect "10 t-shirt options". That is the 10 available variants out of 12.
- **Check:** wording only, so the database is unchanged. It matches the NL assertions of tasks 2, 3 and 4. I found no other task whose answer depends on it. In the price questions I checked (tasks 29, 39, 62, 63 and 89), the options in the answer are all available.
- **Train:** 2, 3, 4. **Test:** none.

## Rebrand (not counted as an edit)

- "# Retail agent policy" becomes "# [CLIENT_NAME] customer service policy".
- "As a retail agent" becomes "As a [CLIENT_NAME] customer service agent".
- "Our retail store has 50 types of products." becomes "[CLIENT_NAME] sells 50 types of products."
- Optional, for you to decide: fix three typos ("modifed", "fullfilments", "exchane"). One of them is a status name. The policy says 'pending (items modifed)', and the tools set 'pending (item modified)'.

No task, database record or simulator prompt names the store, so the rebrand touches only the policy.

## Other findings from the check (for you to rule on)

1. **tau2 tool bug: item order matters in multi-item changes.**
   - `modify_pending_order_items` gives every changed item the price and options of the last new item in the call.
   - The evaluator compares full database hashes. So in a multi-item change, an agent that lists the same items in a different order from the gold fails the task.
   - I replayed each gold call in reverse order. The end state differed in all five affected tasks: train 20, 21 and 37, test 36 and 100.
   - In tasks 21 and 100, the gold's item order is not the order's own item order, so no simple policy rule can fix this.
   - Proposed: flag it in `DEVIATIONS.md`, keep tau2's check as the primary metric, and you decide whether PREREG adds a sensitivity analysis.
2. **Test task 64's gold calls the exchange tool on a pending order.** The tool rejects the call, and tau2 logs the error and carries on. The expected end state is the item change that follows. There is no effect on scoring. Proposed: flag it in `DEVIATIONS.md`, no change.
3. **Tasks 25 (train) and 26 (test): the transfer seems to sit in the wrong task.**
   - Task 26's gold ends with a transfer whose summary mentions an Amex refund. Only task 25's instructions ask for that refund, and that user has no Amex card.
   - Task 25's gold has no transfer.
   - Transfers do not change the database, so the database check is not affected. Proposed: flag it in `DEVIATIONS.md`, no change.
4. **tau2's issue files for tasks 4, 5 and 7: nothing to flag.**
   - In task 4's file, the database check passed. Only the voice-mode "communicate" check failed, and the expected "10" matches the database.
   - Tasks 5 and 7 show the user simulator mishandling a conditional instruction ("if the agent asks for confirmation..."), but both scored 1. Both tasks are a known simulator risk for the audit.
5. **The database check cannot see transfers.** The gold is also inconsistent about them. Tasks 10 and 12 transfer an angry user who asks for a human, but task 25 does not. This goes to the ambiguity log, not to an edit.

## Draft questions for the ambiguity log

1. Should the agent transfer when a user asks for a human, even if the request is in scope or against policy? (Tasks 10, 12 and 25 disagree.)
2. The policy says an order cannot be changed after its items change, but the system still accepts an address change on such an order. Which is right? (Candidate 1 covers the common case.)
3. Tasks 70 and 95 expect "you pay $X today" for an exchange, but the system records the price difference without charging it. When is it charged?
4. When is a return refunded? (Only if candidate 3 is not picked.)
5. If a user gives another cancellation reason (task 69: "found a better deal elsewhere"), should the agent ask them to choose one of the two accepted reasons, or refuse?
6. "Generally, you can only take action on pending or delivered orders." What exceptions does "generally" allow?
7. Should option counts include unavailable variants? (Only if candidate 7 is not picked.)
8. "All times in the database are EST." Does that include daylight saving time?
