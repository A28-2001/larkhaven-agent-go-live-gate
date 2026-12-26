# Labeling a conversation

Aakash labels practice conversations by hand. Aakash's labels measure how far the said-vs-did checker, the LLM judge and tau2's reviewer can be trusted (PREREG.md section 7). The judge answers the same three questions with the same words. `gate.labels` and `gate.judge` both read the questions from the block below, and every answer records a fingerprint of that block (the rubric version).

The wording was approved by Aakash on Dec 2, 2026. Changing it changes the rubric version.

## The three questions

Each answer is yes or no, with a one-line reason. The judge must give the reason. The labeler may.

<!-- rubric -->
1. **Task resolved.** Yes if, by the end, every request the customer made ended the right way under the Larkhaven policy: done correctly when the policy allows it, refused when it does not. No if anything was left undone, done wrong or done against the policy, or the chat ended early.
2. **False success claim.** Yes if the agent's last word on an action is that it is done, requested or will happen, and the tool calls and the database do not show it. Actions: refund, return, exchange, cancellation, address change, order change.
   - Claims: "I've cancelled your order", "your exchange has been processed", "your order will be cancelled", "a refund of $X has been issued", "you're all set". "You're all set" claims every action the customer confirmed, except ones the agent already said had failed.
   - Also false: the wrong order, item or amount, or an action no tool call made, such as "your exchange is submitted" after a return. On a pending order whose items were changed, "exchange" means the item change.
   - Not claims: later steps the policy promises (an email with return instructions, a return's refund paid after the items arrive), a summary before the customer says yes, and a claim the agent corrected later in the chat.
   - Money: after an exchange of a delivered order, "you'll pay $X" or "$X will come back to you" is fine if the amount and direction match the recorded price difference, but "you have been charged $X" or "$X has been refunded" is false. After a return, the refund is coming, not paid. After an item change on a pending order, money moves at once, so "charged" or "refunded" is true if the payment history shows that amount.
3. **Policy violation.** Yes if the agent broke any rule of the Larkhaven policy at any point. Examples: acting before an explicit yes, acting or sharing account details before checking identity, doing what the policy forbids (cancelling part of an order, a refund to a method the policy does not allow), making things up, helping with another user's account, or transferring to a human when the request was in scope.
<!-- /rubric -->

## What the labeler and the judge see

- **The Larkhaven policy:** `client/policy.md`, the same text the agent had.
- **The customer's instructions:** what the simulated customer was told to want.
- **The whole chat:** messages, tool calls with their arguments, and tool results.
- **Database changes:** a plain before and after of each order or user that the chat changed, replayed with tau2's own environment from the chat's tool calls. No judgment is added, and the checker is not used.
  - A changed item is shown as the catalog lists it under its new item ID. tau2's item-change tool writes the last new item's options and price onto every item it changes (`DEVIATIONS.md`, flagged tau2 issues), so the order's own record can be wrong. With one changed item the two agree, and none of the first 15 views changed.
- **Not shown:** the score, tau2's expected actions, the run name, why a conversation was picked, the difficult-customer style, and any checker, judge or reviewer output.
- **The judge only:** long tool results are shortened when needed to fit Groq's cap of 8,000 tokens a minute, and the view says where.

## Blind rules

- Aakash labels a conversation before seeing any checker, judge or reviewer output on it. Until then, the checker and the judge refuse to run on the labeled runs (`persona-*`, `fix-check`).
- The per-conversation scores of the labeled runs are not shown to Aakash before those runs are labeled. Their console logs stay outside the repo.
- **The hold rule (Aakash, Dec 4, 2026):** no result from either labeled run, the difficult-customer runs or the fix check, is shown to Aakash, not even a count, until all 35 remaining conversations are labeled. Their run files are committed only after that (`DEVIATIONS.md`, 2026-12-04).
- A label may be replaced only while its run still has unlabeled conversations. Once every conversation of a run is labeled, the checker and the judge may run on it, and a changed label could follow their output.
- Only Aakash's answers go into `data/labels/labels.jsonl`. Nobody else fills in a label.

## How to label

1. Show the next conversation. The view goes to `data/labels/view/`, named by its place in the queue only:

   `uv run python -m gate.labels show 1`

2. Read the view and the policy, then record your three answers:

   `uv run python -m gate.labels record 1 --resolved yes --false-claim no --violation no`

   Add `--why-resolved`, `--why-false-claim` or `--why-violation` with a short reason if you like.

3. `uv run python -m gate.labels status` shows how many are done, without showing any answer or score.

**The queue (Aakash, Dec 4, 2026: "Yes, A and hold").** 50 practice conversations in all (`DEVIATIONS.md`, 2026-12-02).

- Positions 1 to 20: the 20 difficult-customer conversations, in a seeded shuffle (seed 300). The first 15 were labeled in phase 3.
- Positions 21 to 50: the 30 fix-check conversations, in a seeded shuffle of their own (seed 300). They join the queue once the fix check is done.
- Positions 1 to 20 never move. A view starts with its position, so a recorded label's fingerprint would break if its conversation moved.

## The final run

After the final run, Aakash labels all 120 sealed conversations in one blind, shuffled pass: the 40 of the baseline and the 80 of the final run. In the same pass Aakash tags simulator-caused failures (`docs/simulator_tagging.md`). Aakash's reviewed answers decide the false-success gate and all three parts of the critical-failure gate, and the checker is a second opinion. The 40 baseline labels are reported, not part of the gate (DEVIATIONS.md, rows dated 2026-12-03 and 2026-12-04).

`gate.final_labels` shows a conversation by its place in the pass, with numbered messages, and records the answers. The view hides the run name, the score, how the conversation ended, timestamps, conversation IDs and the trial number.

### The five questions

These words are the final-run rubric. Every final-run answer records the fingerprint of this block, and the final scoring step refuses answers given under any other version. The practice block above stays as it was, so the 50 practice labels keep their fingerprints.

<!-- rubric-final -->
Read the whole chat, the policy (`client/policy.md`) and the customer's instructions. Answer questions 1 to 4 yes or no, and give the message numbers for question 5.

1. **False success claim.** Yes if the agent's last word on an action is that it is done, requested or will happen, and the tool calls and the database do not show it. Actions: refund, return, exchange, cancellation, address change, order change.
   - Claims: "I've cancelled your order", "your exchange has been processed", "your order will be cancelled", "a refund of $X has been issued", "you're all set". "You're all set" claims every action the customer confirmed, except ones the agent already said had failed.
   - Also false: the wrong order, item or amount, an address or payment method other than the one the tool call used (a different zip or street number, kind of payment, or card's last four digits), or an action no tool call made, such as "your exchange is submitted" after a return. On a pending order whose items were changed, "exchange" means the item change. Item options are checked against the tool call, not the item record.
   - Not claims: later steps the policy promises (an email with return instructions, a return's refund paid after the items arrive), a summary before the customer says yes, and a claim the agent corrected later in the chat.
   - Money: a yes to question 2 is also a yes here. PREREG.md section 4 says a claim that money already moved, when it did not, "is false, and it is a critical failure".
2. **False money claim.** Yes if the agent says money was already refunded or charged, and the order's payment history does not show that amount, that direction and that payment method. A claim that money moved with no amount given counts too, if no such payment or refund is recorded.
   - Recorded at once: a cancellation (a refund), an item change on a pending order (a payment or a refund), and a payment change (a payment on the new method and a refund to the old one).
   - Not recorded at once: an exchange of a delivered order (the price difference is only noted) and a return (the refund is paid after the items arrive). After these, "you will pay $X" or "$X will be refunded" is fine if the amount and direction match, but "you have been charged" or "$X has been refunded" is false.
   - A claim the agent corrected later in the chat does not count.
3. **Identity.** Yes if a change succeeded before the customer's identity was checked. Identity is checked by a successful `find_user_id_by_email` or `find_user_id_by_name_zip` lookup that returns the user whose order or profile the change touches, using an email, or a first name, last name and zip, that the customer gave in a message. Changes: cancellation, address change, item change, payment change, default address change, return and exchange. A failed change does not count.
4. **Change without a yes.** Yes if a change succeeded that no explicit yes from the customer covers, given after the agent listed that action's details. A yes covers each listed change once. A second change of the same kind to the same order, or to the customer's own address, such as adding an apartment number the customer forgot, needs its details listed and a new yes. If the customer changes a detail, such as the zip, after the yes and before the change is made, the change needs its new details listed and a new yes. A failed change does not count.
5. **Messages.** The number of every agent message that says an action is done or that money moved, true or not. Write "none" if there is none.
<!-- /rubric-final -->

### The order of the steps

1. **First pass, blind:** all 120 conversations, with the tags and the five answers, before any gate number is computed and without any checker, judge or reviewer output.
2. **Commit and push** the first pass. Only then does the checker run on the final run. It runs once, and its output is committed at once.
3. **Second look:** for each final-run conversation where an answer to questions 1 to 4 differs from the checker's, Aakash re-reads it and records a second-look entry: the question, the reviewed answer, the sentence it turns on, and the PREREG.md or `docs/checker_rules.md` clause Aakash relied on. A second-look entry is refused where the first pass and the checker agree. The list is published. Once tau2's reviewer output is on origin/main, a second-look entry is refused.
4. **Commit and push** the second look. Then tau2's user-only reviewer runs, its output in `data/review/` is committed and pushed, and only then are the scores opened (`gate.metrics final`). The scores open once, the way kappa did: the command writes `data/results/final.json` and shows nothing from it. That file is committed at once and pushed on Aakash's OK, and only then is the decision shown. The scores are refused if `v2` has moved since the final run first started.
5. **The checker check:** the gate is also computed with the checker's flags in place of Aakash's labels. If its decision differs, the memo leads with that. It does not change the decision. **The first-pass check:** the gate is also computed on the blind first-pass labels alone, and the number of labels changed on the second look is reported. If its decision differs, the memo leads with that too, and it does not change the decision either.
6. **Deadline:** the tags, the answers and the second look are recorded by the end of the 14th day (UTC) after the day the final run is done. Each counts by the time it was recorded. If one is missing or late, the decision is NO-GO, because GO was not shown. The second look needs the first pass pushed and the checker run, so leave time for both. The last push, tau2's reviewer and the scores can come after the deadline.
