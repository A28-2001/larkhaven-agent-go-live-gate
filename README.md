# Agent Go-Live Gate

A pre-registered go/no-go evaluation of a retail customer-support AI agent, built on Sierra's open-source [tau2-bench](https://github.com/sierra-research/tau2-bench) retail domain ([paper](https://arxiv.org/abs/2506.07982)).

**Status: pre-registered** (`PREREG.md`, tag `prereg`). **No results yet.**

**Headline:** "Decision: [GO/NO-GO]. The agent resolved [X]% of 40 held-out tasks (95% CI [L-U]), with false success claims in [Y] of the 40, against a pre-registered limit of zero."

Links: report [TODO] · memo [TODO] · [pre-registration](PREREG.md) [TODO] · [deviations](DEVIATIONS.md) · [spec](SPEC.md)

Single author. Code written with Claude Code; test design, thresholds, labels and decisions are mine.

## What this is and is not

This is a simulated launch decision for a fictional retailer. It is not a real customer deployment. There are no real customers, integrations, security review or incidents.

The benchmark is tau2-bench, not something new. The client policy is edited, so scores here are not comparable to the public tau2 leaderboard.

## Reproduce

Requires [uv](https://docs.astral.sh/uv/) and git.

```bash
git clone --recurse-submodules [REPO_URL]
cd agent-go-live-gate
uv sync
cp .env.example .env   # add your own free-tier keys
uv run python -m gate.runner configs/smoke.yaml --dry-run
```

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
