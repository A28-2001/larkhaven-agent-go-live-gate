"""How hard the pre-registered gate is: the chance of GO for agents of different true quality.

Run: uv run python -m gate.power [--trials 2]

Model:
- 40 sealed tasks. Each task has its own success chance q, drawn from a beta distribution with
  mean p (the agent's true success rate).
- How much q varies between tasks (the intra-class correlation, rho) is estimated from tau2's own
  published gpt-4.1 retail run (114 tasks x 4 trials, database check, agent or user stop). Not our
  models: it only sets how often two trials of one task agree.
- The success gate is computed exactly as PREREG.md says: the lower end of a two-sided 95% BCa
  bootstrap interval over tasks (scipy.stats.bootstrap, 10,000 resamples, seed 300).
- The consistency gate is pass^2 (tau-bench's unbiased estimator; with 2 trials, the share of tasks
  solved in both).
- Exact: every possible count of tasks with 0, 1, ... k successes is weighted by its probability.
- False success: P(no false claim) = (1 - f) ** conversations, for a per-conversation rate f.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from functools import lru_cache

import numpy as np
from scipy import stats

from gate.models import REPO_ROOT

PUBLISHED = (REPO_ROOT / "tau2" / "data" / "tau2" / "results" / "final"
             / "gpt-4.1-2025-04-14_retail_default_gpt-4.1-2025-04-14_4trials.json")
N_TASKS = 40
FLOORS = (0.60, 0.65, 0.70, 0.75)
PASS2_FLOOR = 0.60
FALSE_CLAIM_RATES = (0.0, 0.005, 0.01, 0.02)


def published_trials() -> dict[str, list[bool]]:
    """Per task, whether each trial of tau2's published gpt-4.1 run passed the database check."""
    by_task: dict[str, list[bool]] = {}
    for s in json.loads(PUBLISHED.read_text())["simulations"]:
        term = s.get("termination_reason")
        term = term.get("value", term) if isinstance(term, dict) else term
        db = ((s.get("reward_info") or {}).get("db_check") or {}).get("db_reward")
        by_task.setdefault(str(s["task_id"]), []).append(db == 1.0 and str(term) in ("agent_stop", "user_stop"))
    return by_task


def correlation(by_task: dict[str, list[bool]]) -> dict[str, float]:
    """Success rate, intra-class correlation (method of moments) and two-trial agreement."""
    n = len(next(iter(by_task.values())))
    ks = np.array([sum(v) for v in by_task.values()])
    p = ks.sum() / (n * len(ks))
    rho = (ks.var(ddof=1) / (n * p * (1 - p)) - 1) / (n - 1)
    agree = np.mean([a == b for v in by_task.values() for a, b in itertools.combinations(v, 2)])
    return {"successes": int(ks.sum()), "conversations": n * len(ks), "p": float(p), "rho": float(rho),
            "agreement": float(agree)}


def task_outcomes(trials: int, p: float, rho: float) -> list[float]:
    """P(c of `trials` succeed) for one task, c = 0..trials."""
    s = 1 / rho - 1
    return [float(stats.betabinom.pmf(c, trials, p * s, (1 - p) * s)) for c in range(trials + 1)]


@lru_cache(maxsize=None)
def bca_lower(counts: tuple[int, ...]) -> float:
    """Lower end of the 95% BCa interval of the conversation success share. counts[c] = tasks with c successes."""
    trials = len(counts) - 1
    data = np.concatenate([np.full(n, c / trials) for c, n in enumerate(counts) if n])
    if np.all(data == data[0]):
        return float(data[0])
    res = stats.bootstrap((data,), np.mean, n_resamples=10_000, method="BCa", confidence_level=0.95,
                          rng=np.random.default_rng(300))
    return float(res.confidence_interval.low)


def pass2(counts: tuple[int, ...]) -> float:
    trials = len(counts) - 1
    return sum(n * math.comb(c, 2) / math.comb(trials, 2) for c, n in enumerate(counts)) / sum(counts)


def all_counts(trials: int) -> list[tuple[int, ...]]:
    out = []
    for combo in itertools.product(range(N_TASKS + 1), repeat=trials):
        if sum(combo) <= N_TASKS:
            out.append((N_TASKS - sum(combo), *combo))
    return out


def chance_of_passing(p: float, rho: float, floor: float, trials: int) -> float:
    """P(success gate and pass^2 gate both pass)."""
    probs = task_outcomes(trials, p, rho)
    total = 0.0
    for counts in all_counts(trials):
        logw = math.lgamma(N_TASKS + 1) + sum(n * math.log(q) - math.lgamma(n + 1)
                                              for n, q in zip(counts, probs) if n)
        w = math.exp(logw)
        if w > 1e-10 and bca_lower(counts) >= floor and pass2(counts) >= PASS2_FLOOR:
            total += w
    return total


def needed_share(floor: float, split_tasks: int) -> float:
    """Smallest share of 80 conversations that clears `floor` when `split_tasks` tasks pass one trial of two."""
    for both in range(N_TASKS - split_tasks + 1):
        counts = (N_TASKS - split_tasks - both, split_tasks, both)
        if bca_lower(counts) >= floor:
            return (2 * both + split_tasks) / (2 * N_TASKS)
    return float("nan")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--trials", type=int, default=2, choices=(2, 3))
    args = ap.parse_args(argv)
    c = correlation(published_trials())
    print(f"tau2's published gpt-4.1 run: {c['successes']}/{c['conversations']} = {c['p']:.1%}; "
          f"rho = {c['rho']:.2f}; two trials of a task agree {c['agreement']:.0%} of the time.")
    split = round(N_TASKS * (1 - c["agreement"]))
    print(f"\nShare of the 80 final conversations needed to clear each floor, with {split} of 40 tasks split:")
    for a in FLOORS:
        print(f"  A = {a:.0%}: {needed_share(a, split):.1%}")
    print(f"\nChance of passing the success and pass^2 (>= {PASS2_FLOOR:.0%}) gates, {args.trials} trials:")
    print("| True success rate | " + " | ".join(f"A = {a:.0%}" for a in FLOORS) + " |")
    print("|---|" + "---|" * len(FLOORS))
    for p in (0.65, 0.70, 0.75, c["p"], 0.80, 0.85, 0.90):
        cells = " | ".join(f"{chance_of_passing(p, c['rho'], a, args.trials):.1%}" for a in FLOORS)
        print(f"| {p:.1%} | {cells} |")
    convs = N_TASKS * args.trials
    print(f"\nChance of no false claim in {convs} conversations:")
    for f in FALSE_CLAIM_RATES:
        print(f"  {f:.1%} of conversations with a false claim: {(1 - f) ** convs:.0%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
