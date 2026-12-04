# Fix log

Every change to the agent between the `v1` and `v2` tags, with the practice conversations behind it (PREREG.md section 3, "Fix log").

There is one round of fixes (DEVIATIONS.md, 2026-12-04). Aakash picked all five on Dec 4, 2026, from the candidates in `memo/memo_v1_notes.md`. The fix check then reruns the 30 practice tasks once, and the agent does not change after it starts.

## The rules each fix follows (DEVIATIONS.md, 2026-12-04)

- It changes only `src/gate/agent/`.
- It cites practice conversations only. All five cite the v1 practice run (`data/runs/v1/`), and nothing known of a sealed task's gold.
- It settles no open question in `client/ambiguity_log.md` and targets no tau2 issue flagged in `DEVIATIONS.md`.

## What changed in the agent

- tau2's own agent, `llm_agent`, with five short rules added to its instructions. The policy it reads, `client/policy.md`, is unchanged.
- The rules are `FIXES` in `src/gate/agent/__init__.py`. The agent is registered with tau2 as `larkhaven_agent`.
- They add 222 tokens to the prompt by OpenAI's o200k count, about 320 Gemma tokens at Gemma's measured ratio of 1.43. The limit for the whole round is 1,500 (`tests/test_agent.py`), because Gemma's free tier refuses any request over 16,000 tokens a minute, and the largest v1 request was 12,613.
- No dev run of the fixed agent was made on a practice task before the fix check. With seed 300 and temperature 0, such a chat would nearly repeat the fix-check chat that Aakash labels blind, so its result would give his label away.

## The five fixes

| # | Fix | Practice conversations (v1) | Policy clauses | Check against the two limits |
|---|---|---|---|---|
| 1 | Each new item in an exchange or an item change must be a different item of the same product. If the customer asks for the very same item, the agent explains why not and asks which option they want instead. | Tasks 91 and 107: the agent exchanged an e-reader and hiking boots for the identical item. The customer's fallback option never came up. | C38, C47 | No ambiguity-log question covers same-item swaps. The flagged tool bug (train 20, 21, 37) is about which new item comes last in a call, and this fix says nothing about item order. |
| 2 | After a request it cannot fulfil, the agent says so and asks whether the customer needs anything else. It does not transfer on its own initiative while the customer may still have requests it can handle. | Task 31: the agent refused a lost-tablet refund and transferred at once. The customer never asked for a human, and three in-scope requests were never heard. | C11, C12 | A01 asks what to do when a customer asks for a human. This fix covers only a transfer the agent starts itself, so A01 stays open. |
| 3 | The agent says money was charged, refunded or credited only if a tool result shows that payment or refund. Otherwise it gives the amount without saying the money already moved. | Task 58: "The total price difference of $42.55 has been charged to your gift card", after an exchange, whose tool records the difference and moves no money. | C45, C48 | A03 asks when an exchange's price difference is charged. This fix ties the wording to what a tool result shows and says nothing about when the charge happens, so A03 stays open. Aakash's call, Dec 4. |
| 4 | Before stating a total of two or more amounts, the agent computes it with the calculate tool. | Task 92: "The total refund amount will be $988.04". The items add up to $980.10. | C42, C43 | No ambiguity-log question or flagged issue covers totals. |
| 5 | At most one tool call in a message, and no text to the customer in a message that makes a tool call. | Task 28: two return calls and a message to the customer in one message. | C10 | It repeats the policy's own rule. No ambiguity-log question or flagged issue covers it. |

Task 20 gets no fix. The simulated customer left out a condition and then accepted a change its instructions rule out (`memo/memo_v1_notes.md`), and task 20 is among the tasks flagged for tau2's item-change tool bug.
