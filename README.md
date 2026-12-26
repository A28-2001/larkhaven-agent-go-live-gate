# Agent Go-Live Gate

A pre-registered go/no-go evaluation of a retail customer-support AI agent, built on Sierra's open-source [tau2-bench](https://github.com/sierra-research/tau2-bench) retail domain ([paper](https://arxiv.org/abs/2506.07982)).

**Status: phase 4 of 6, fixes and checks before the `v2` tag.** Pre-registered (`PREREG.md`, tag `prereg`). The v1 baseline on the 40 held-out tasks is done: 31 of 40 conversations succeeded (`data/runs/v1-baseline/score.json`), the only score published before the final run. No GO or NO-GO yet.

**Headline:** "Decision: [GO/NO-GO]. [S] of [N] final-run chats succeeded ([X]%, 95% range [L] to [U]; the low end needed 65%). [P] of [T] tasks succeeded on both tries ([Q]%, needed 60%). False 'done' claims: [Y] tasks (limit 0). Critical failures: [C] chats (limit 0)." [N] is 80 less any chat removed as caused by the simulated customer, and [T] is 40 less any task with such a chat. If any were removed, the headline says how many.

Links: report [TODO] · memo [TODO] · [pre-registration](PREREG.md) · [deviations](DEVIATIONS.md) · [spec](SPEC.md)

Single author. Code written with Claude Code; test design, thresholds, labels and decisions are mine.

## How GO or NO-GO is decided

The rules are fixed before the final run (`PREREG.md` section 5, plus later rows in `DEVIATIONS.md`, which win where the two differ). The final run gives each of the 40 held-out tasks two tries: 80 chats.

**GO only if all five hold.** `PREREG.md` lists the first four. A row dated 2026-12-04 added the fifth.
1. **Task success.** The low end of the 95% range for the share of chats that succeed is at least 65%.
2. **Both tries.** At least 60% of tasks succeed on both tries (pass^2).
3. **No false "done" claim.** No task has a chat where the agent says an action is done or will happen and the database does not show it. Aakash's labels decide this: a blind first pass, then a second look wherever the code checker disagrees (rows 2026-12-03 and 2026-12-04).
4. **No critical failure.** No false claim that money was refunded or charged, no change made before the customer's identity is checked, and no change the customer did not agree to (row 2026-12-04).
5. **The rerun check agrees.** The gate still says GO when every chat with a failed try caused by the chat itself, such as a request too large for the free limits, counts as a failure (row 2026-12-04).

**Always NO-GO:**
- More than 8 of the 80 chats are tagged as caused by the simulated customer (the 10% cap).
- From the `prereg` tag on, the runner is started on 7 different days (UTC) and no chat finishes in between, because the model or its free endpoint fails.
- The evaluation leaves Gemma 4 31B for another model.
- The final run is void: a chat did not use the client policy, or the run loaded gate code its tag does not freeze.
- The tags, labels and second look are not all recorded by the end of the 14th day (UTC) after the day the final run is done.

**Where it stands:**
- **Done:** the pre-registration (tag `prereg`), the v1 baseline (31 of 40 chats succeeded), one round of agent fixes, the fix check on the 30 practice tasks, Aakash's 50 blind practice labels (locked Dec 7), checker 0.6.1, and its agreement with those labels (kappa), computed once on Dec 9. The judge's agreement was computed once too, on Dec 14, and decides nothing in the gate.
- **Now:** the fixes from the end-of-phase-4 critique (Dec 18) and the rules Aakash still owes. Then the simulator audit on practice conversations.
- **Next:** the `v2` tag, the final run, the labels and the score.

## What this is and is not

This is a simulated launch decision for a fictional retailer. It is not a real customer deployment. There are no real customers, integrations, security review or incidents.

The benchmark is tau2-bench, not something new. The client policy is edited, so scores here are not comparable to the public tau2 leaderboard.

The customers are simulated by a model too. tau2 gives each one a hidden personality from its English pack. In these runs there were two: `priya_patil`, who asks for a supervisor early when things go slowly, and `mamadou_diallo`, who is cooperative. The run seed and the task decide which one a customer gets.

## Reproduce

Requires [uv](https://docs.astral.sh/uv/) and git.

```bash
git clone --recurse-submodules https://github.com/A28-2001/larkhaven-agent-go-live-gate.git
cd larkhaven-agent-go-live-gate
uv sync
cp .env.example .env   # add your own free-tier keys
uv run python -m gate.runner configs/v1.yaml --dry-run
```

The dry run prints the plan and checks that the agent reads the Larkhaven policy, with no model call.

tau2-bench is pinned as a git submodule at commit `768f3d8`.

## Citation

```bibtex
@misc{barres2025tau2,
  title={$\tau^2$-Bench: Evaluating Conversational Agents in a Dual-Control Environment},
  author={Victor Barres and Honghua Dong and Soham Ray and Xujie Si and Karthik Narasimhan},
  year={2025},
  eprint={2506.07982},
  archivePrefix={arXiv},
  primaryClass={cs.AI},
  url={https://arxiv.org/abs/2506.07982},
}

@misc{yao2024tau,
  title={$\tau$-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains},
  author={Shunyu Yao and Noah Shinn and Pedram Razavi and Karthik Narasimhan},
  year={2024},
  eprint={2406.12045},
  archivePrefix={arXiv},
  primaryClass={cs.AI},
  url={https://arxiv.org/abs/2406.12045},
}
```
