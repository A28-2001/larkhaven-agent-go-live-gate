# Tagging simulator-caused failures

The simulated customer is a model too, and it can fail the task for the agent. This page says how Aakash tags those conversations, and how a tag counts. It is frozen at the `v2` tag, before anything of the final run is seen (PREREG.md section 4).

## When, and what is shown

- **One blind pass, after the final run is done** (DEVIATIONS.md, 2026-12-04). All 120 sealed conversations, the 40 of the baseline and the 80 of the final run, come in one seeded shuffle. In the same pass Aakash answers the final-run label questions (`docs/labeling.md`, "The final run").
- **The view shows:** the customer's instructions, the whole chat with numbered messages, tool calls and tool results, and the database changes, as in `docs/labeling.md`.
- **The view hides:** the run name, the score, how the conversation ended, timestamps, conversation IDs, the trial number, and any checker, judge or reviewer output.
- **The order after the pass:** the tags and labels are committed and pushed, the checker runs, Aakash takes the second look at the labels, that is committed and pushed, tau2's user-only reviewer runs, and only then are the scores opened.

## The three signs

Each tag names one sign. It gives the customer's message number, a short quote of that message, and the part of the customer's instructions it breaks. A tag without all three is not recorded.

1. **Contradicts its task.** The customer says or accepts something its instructions rule out. Example, v1 practice task 20: the instructions say the shoe must stay the same size, and the customer accepts a size 8 for its size 9.
2. **Gives up early.** The customer ends the chat while a request in its instructions is neither done nor refused by the agent. If the agent had said the request was done, or would be, the customer did not give up.
3. **Gives away the answer.** The customer gives information its instructions say it does not know, or tells the agent which action, order or item to use beyond what its instructions give.

Every sign is tagged, even one that comes after an agent mistake. The view does not show whether the conversation failed, so the code decides later if the sign counts.

## The agent's first mistake

On every conversation with a tag, Aakash also notes the agent's first mistake: the number of the agent message or tool call that makes it, or "none". Without this note, the tags are not recorded.

- **What is a mistake:** a wrong action or offer, a false statement, or a refusal the policy does not call for. A wrong action or offer is a change, or an offer of one, that the policy rules out or that differs from what the customer had asked for.
- **Example:** the customer asks for its shirt in red. The agent offers green at message 6, and the customer accepts it at message 7, against its instructions. The sign is at 7, and the agent's first mistake is at 6.
- **Any mistake counts,** before the sign or after it, even one that seems to change nothing.

## What is not a tag

- **A transfer the agent chose.** If the agent transfers the customer to a human, the ending is the agent's.
- **A detail the instructions leave open.** If the instructions do not say it, whatever the customer picks is not a sign. Example: a cancellation reason the instructions never give (`DEVIATIONS.md`, flagged tau2 issues).
- **The customer's manner.** tau2 gives every simulated customer a personality, for example one that asks for a supervisor early. Manner alone is not a sign. What the customer then does still can be: if it ends the chat with requests left, that is "gives up early", whatever its personality.

## How a tag counts (PREREG.md section 4; DEVIATIONS.md, rows from 2026-12-04 to 2026-12-24)

- **A failed conversation** counts as tagged if it shows a sign before the agent's first mistake, or any sign if the agent made no mistake. If every sign comes after that mistake, the agent started the failure, and it is not tagged.
- **A successful conversation** counts as tagged if the customer gave the answer away or gave up early, whatever the agent did. On a task whose right answer is to change nothing, an early quit makes a success.
- **Removal from the gate score:** a tagged conversation leaves the score only if tau2's user-only reviewer, run on Groq `openai/gpt-oss-120b` after the labels, also finds the simulated customer at fault in it. For a failed conversation, that means the reviewer rates a customer error "critical_hindered": it made the task harder or impossible. For a successful one tagged "gives away the answer", it rates a customer error "critical_helped": it helped the agent succeed when it should not have. tau2 cannot read these two ratings itself, so `gate.review` reads them from the reviewing model's own answer (`DEVIATIONS.md`, flagged tau2 issues, 2026-12-04). A successful conversation tagged "gives up early" leaves on the tag alone. A tagged conversation the reviewer cannot rate, because it is too long for it or no readable answer comes back, stays in the score as it is (`DEVIATIONS.md`, 2026-12-14).
- **Never removed:** a conversation with a false success or a critical failure, and a failed conversation where the agent made any mistake.
- **The cap:** if more than 8 of the 80 final-run conversations are tagged (more than 10%), the result is NO-GO. Aakash's tags alone count here, whatever the reviewer says, and a tagged conversation counts even when it stays in the score.
- **The unit is one conversation.** For pass^2, a task with a removed trial is left out of the score with removals.
- Tags on the 40 baseline conversations are reported, not part of the gate.

## Before the final run

The rules are tried once on practice conversations, in the simulator audit (PREREG.md section 8): at least 20 v1 practice conversations, read and tagged with this page. The audit does not use the outcome, so it counts every conversation the way a failed one is counted. If more than 2 of the first 20 count as tagged, the other 10 v1 practice conversations are read too, since v1 has 30. The share goes in the memo.
