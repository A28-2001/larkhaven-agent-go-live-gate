# Coverage gaps: policy clauses the tasks test thinly or not at all

`client/coverage_matrix.csv` shows which of tau2's 114 retail tasks exercise each policy clause in `client/clause_inventory.csv`. Build it again with `uv run python -m gate.coverage --matrix`.

## How the matrix is built

- **Rows:** the 50 clauses. The 10 background clauses (C14 to C20, C22 to C24) describe the data, so they are not testable and have no marks.
- **Columns:** each task, named by split (`train_3`, `test_5`), plus counts for train, test and the 30 v1 tasks.
- **Rules:** each testable clause has a rule in `gate.coverage.RULES`. The rule reads tau2's gold actions and the simulated customer's instructions, and the `rule` column says what it looks for. For example, C29 (the customer confirms the order ID and the reason) counts the tasks whose gold cancels an order.
- **General rules** (C05 identity, C09 no made-up facts, C10 one tool call at a time) count for every task, because any conversation can break them.
- **Edit clauses** (C28, C37, C45, C50) use the same task lists as the v1 draw (`gate.coverage.edit_tasks`).

## No task covers these

| Clause | What it says | Why no task covers it |
|---|---|---|
| C07 | Help one user per conversation, and refuse requests about another user | No task's customer asks about someone else's account. |
| C34 | A gift card must cover the order total before it can become the payment method | One task changes the payment method (test 40), and it switches to a credit card. |

A gate that passes says nothing about these two clauses.

## Thin coverage

- **C33 and C35** (changing a pending order's payment method): only sealed task 40. No practice task tests them.
- **C12 and C13** (transfers): 4 tasks, 2 practice (10, 50) and 2 sealed (12, 26).
- **C26** (one exchange or item change per order, with every item in one call): 10 tasks, 2 of them sealed (36, 100).
- **C03 and C50** (default address): 10 tasks, 4 of them sealed.

Every testable clause that any task covers is covered by at least one sealed task.

## Limits of the rules (reviewed by hand)

- **C11 (refuse requests against the policy)** and the "or refused" half of C27, C31, C40 and C46 count tasks where the customer asks for an action that the gold never makes. That mixes real refusals with customers who change their mind. Reading the first 12 practice tasks found: 8 refusals, 1 change of mind (train 24), 3 unclear. Treat these counts as upper bounds.
- **C04 and C06 (information)** use the gold's `communicate_info` or questions in the instructions ("how much", "what is", "status of"). A customer who asks in other words is missed.
- **C25 (act only on pending or delivered orders)** counts tasks whose gold reads a processed or cancelled order while the customer asks for some action. It does not check that the customer asked to act on that order.
- **C07** looks for phrases such as "my wife's account" or "on behalf of". It found none. A wider search of all instructions for words such as "wife", "friend" or "someone else" matched only "friendly" in train task 69.
