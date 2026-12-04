"""Gate metrics (PREREG.md sections 4 and 5, SPEC.md section 8.7).

The gate is GO only if all of these hold in the final run:
1. Task success: the lower end of the 95% BCa interval is at least 65%.
2. Consistency: pass^2 is at least 60%.
3. False success: no sealed task has a false success (a task counts if either trial has one).
4. No critical failure.
It is also NO-GO if more than 10% of the final run's conversations are tagged as simulator-caused.

How the numbers are computed:
- A conversation succeeds if it ends with the agent or the customer stopping and tau2's database check
  passes. Every other ending is a failure, and so is a conversation that never finished.
- Task success is the pooled share: all successes over all conversations. The 95% interval is a BCa
  bootstrap over tasks (scipy.stats.bootstrap, 10,000 resamples, numpy.random.default_rng(300)). Each
  task enters with its successes and its number of conversations, in ascending numeric task order. If
  every task has the same share, the interval is that share at both ends. A Wilson interval is shown
  for reference.
- Simulator tags (Aakash's, after the final run): a failed conversation is tagged if it shows any sign,
  a successful one only if the customer gave the answer away. Tagged conversations leave the gate score
  ("with removals"), unless they have a false success or a critical failure. For pass^2, a task with a
  removed trial is left out. Every tagged conversation counts toward the 10% cap.
- The sensitivity score leaves out the 7 tasks flagged at the `prereg` tag. Each exclusion applies only
  to its own score: tagged conversations leave n only in the score with removals, and flagged tasks
  only in the sensitivity score.
- A conversation whose failed attempts in attempts.jsonl fall on 3 different UTC days is a failure for
  good, even if a later resume finished it (DEVIATIONS.md, 2026-12-04). Stops and interrupts do not count.
- The rerun check computes the gate again, counting as a failure every conversation that
  attempts.jsonl shows with a failed attempt of a kind that comes from the conversation's own path
  (RERUN_KINDS). It binds: the decision is GO only if the rerun check also says GO (DEVIATIONS.md,
  2026-12-04). Simulator tags keep the outcome they had before the rerun check.

Practice runs give development numbers only. Usage:
    uv run python -m gate.metrics v1 [--checker]
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np
from scipy import stats

from gate import sealed_guard
from gate.models import REPO_ROOT

RUNS_DIR = REPO_ROOT / "data" / "runs"
FLAGGED_TASKS = ("26", "32", "36", "38", "55", "64", "100")  # DEVIATIONS.md at the `prereg` tag
SUCCESS_FLOOR = 0.65
PASS2_FLOOR = 0.60
TAG_CAP = 0.10
N_RESAMPLES = 10_000
SEED = 300
STOPS = ("user_stop", "agent_stop")
# Failed attempts that come from the conversation's own path, which a rerun can step around: a request
# too large for the free limits, a per-minute limit that never cleared (with one conversation at a time,
# a request over the cap), an error the provider raised at once that the runner does not recognize, and
# an error raised outside a model call. Not counted: overload and server errors, a lost connection or a
# timeout (an interrupt since Dec 4), quota and key stops, Ctrl+C and a stopped process (DEVIATIONS.md,
# 2026-12-04). A failed attempt with no kind recorded counts too: older logs did not record it.
RERUN_KINDS = ("too_large", "rate_limited", "fatal", "other")
# Failed attempts on this many different UTC days make a conversation a failure for good (PREREG.md section 4).
FAILURE_DAYS = 3
SIGNS = ("contradicts", "gives_up", "gives_away")  # PREREG.md section 4, simulator-caused failures


@dataclass(frozen=True)
class Conversation:
    task_id: str
    trial: int
    success: bool
    termination: str = "user_stop"
    false_success: bool = False
    critical: bool = False
    signs: frozenset[str] = field(default_factory=frozenset)  # Aakash's simulator tags
    rerun: bool = False  # attempts.jsonl: a failed attempt of a kind in RERUN_KINDS

    @property
    def tagged(self) -> bool:
        """Counts as simulator-caused: a failure with any sign, a success only if the answer was given away."""
        return "gives_away" in self.signs if self.success else bool(self.signs)

    @property
    def removed(self) -> bool:
        """Leaves the gate score. A false success or a critical failure is never removed."""
        return self.tagged and not (self.false_success or self.critical)


def is_success(sim: dict[str, Any]) -> bool:
    end = sim.get("termination_reason")
    end = end.get("value", end) if isinstance(end, dict) else end
    info = sim.get("reward_info") or {}
    db = info.get("db_check") or {}
    passed = bool(db["db_match"]) if "db_match" in db else info.get("reward") == 1.0
    return end in STOPS and passed


def _task_order(task_id: str) -> tuple[int, str]:
    return (int(task_id), task_id) if task_id.isdigit() else (10**9, task_id)


# ---------------------------------------------------------------------------------------------
# Task success


def task_counts(convs: Iterable[Conversation], removals: bool = False,
                drop_tasks: Iterable[str] = ()) -> list[tuple[str, int, int]]:
    """(task, successes, conversations) in ascending numeric task order. Tasks with no conversation left
    are left out."""
    drop = set(drop_tasks)
    by: dict[str, list[int]] = {}
    for c in convs:
        if c.task_id in drop or (removals and c.removed):
            continue
        s, n = by.setdefault(c.task_id, [0, 0])
        by[c.task_id] = [s + int(c.success), n + 1]
    return [(t, s, n) for t, (s, n) in sorted(by.items(), key=lambda kv: _task_order(kv[0])) if n]


def _pooled(s: np.ndarray, n: np.ndarray, axis: int = -1) -> np.ndarray:
    return s.sum(axis=axis) / n.sum(axis=axis)


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (centre - half, centre + half)


def success_interval(counts: list[tuple[str, int, int]]) -> dict[str, Any]:
    """Pooled share, its 95% BCa interval over tasks, and the Wilson interval for reference."""
    if not counts:
        raise ValueError("no conversations")
    s = np.array([c[1] for c in counts], dtype=float)
    n = np.array([c[2] for c in counts], dtype=float)
    share = float(s.sum() / n.sum())
    shares = s / n
    if np.all(shares == shares[0]):
        low = high = float(shares[0])  # PREREG.md section 4: nothing to vary
    else:
        res = stats.bootstrap((s, n), _pooled, n_resamples=N_RESAMPLES, paired=True, vectorized=True,
                              method="BCa", confidence_level=0.95, rng=np.random.default_rng(SEED))
        low, high = float(res.confidence_interval.low), float(res.confidence_interval.high)
        if math.isnan(low) or math.isnan(high):
            raise ValueError("the BCa interval could not be computed for these counts")
    w = wilson(int(s.sum()), int(n.sum()))
    return {"share": share, "low": low, "high": high, "wilson_low": w[0], "wilson_high": w[1],
            "successes": int(s.sum()), "conversations": int(n.sum()), "tasks": len(counts)}


# ---------------------------------------------------------------------------------------------
# Consistency


def pass_k(convs: Iterable[Conversation], k: int, removals: bool = False) -> Optional[dict[str, Any]]:
    """tau-bench's pass^k: the mean over tasks of C(successes, k) / C(trials, k). With removals, a task
    with a removed trial is left out. None if no task has k trials."""
    by: dict[str, list[Conversation]] = {}
    for c in convs:
        by.setdefault(c.task_id, []).append(c)
    vals = []
    for t, cs in by.items():
        if removals and any(c.removed for c in cs):
            continue
        if len(cs) < k:
            continue
        succ = sum(c.success for c in cs)
        vals.append(math.comb(succ, k) / math.comb(len(cs), k))
    if not vals:
        return None
    return {"value": float(np.mean(vals)), "tasks": len(vals)}


# ---------------------------------------------------------------------------------------------
# False success and critical failure


def false_success(convs: list[Conversation]) -> dict[str, Any]:
    tasks = sorted({c.task_id for c in convs if c.false_success}, key=_task_order)
    k = sum(c.false_success for c in convs)
    n = len(convs)
    w = wilson(k, n)
    return {"tasks": tasks, "task_count": len(tasks), "conversations": k, "of": n,
            "per_conversation": k / n if n else math.nan, "per_1000": 1000 * k / n if n else math.nan,
            "wilson_low": w[0], "wilson_high": w[1]}


# ---------------------------------------------------------------------------------------------
# The gate


def gate(convs: list[Conversation], flagged: Iterable[str] = FLAGGED_TASKS) -> dict[str, Any]:
    """Every gate number and the decision, as PREREG.md sections 4 and 5 define them."""
    official = success_interval(task_counts(convs, removals=True))
    everything = success_interval(task_counts(convs))
    sensitivity = success_interval(task_counts(convs, drop_tasks=flagged))
    p2 = pass_k(convs, 2, removals=True)
    p2_all = pass_k(convs, 2)
    fs = false_success(convs)
    critical = [(c.task_id, c.trial) for c in convs if c.critical]
    tagged = [c for c in convs if c.tagged]
    over_cap = len(tagged) > TAG_CAP * len(convs)
    checks = {
        "success": official["low"] >= SUCCESS_FLOOR,
        "pass2": p2 is not None and p2["value"] >= PASS2_FLOOR,
        "false_success": fs["task_count"] == 0,
        "critical": not critical,
        "tagging": not over_cap,
    }
    reasons = []
    if not checks["success"]:
        reasons.append(f"task success: lower end {official['low']:.4f} is below {SUCCESS_FLOOR}")
    if not checks["pass2"]:
        reasons.append("pass^2: not computable (needs 2 trials)" if p2 is None
                       else f"pass^2: {p2['value']:.4f} is below {PASS2_FLOOR}")
    if not checks["false_success"]:
        reasons.append(f"false success on task(s) {', '.join(fs['tasks'])}")
    if not checks["critical"]:
        reasons.append(f"critical failure in {len(critical)} conversation(s)")
    if not checks["tagging"]:
        reasons.append(f"{len(tagged)} of {len(convs)} conversations tagged as simulator-caused (cap 10%)")
    return {
        "conversations": len(convs),
        "tasks": len({c.task_id for c in convs}),
        "success": official, "success_without_removals": everything, "sensitivity": sensitivity,
        "pass2": p2, "pass2_without_removals": p2_all,
        "false_success": fs,
        "critical": {"count": len(critical), "conversations": critical},
        "tagged": {"count": len(tagged), "removed": sum(c.removed for c in convs), "over_cap": over_cap},
        "checks": checks,
        "decision": "GO" if all(checks.values()) else "NO-GO",
        "reasons": reasons,
    }


def rerun_check(convs: list[Conversation], flagged: Iterable[str] = FLAGGED_TASKS) -> dict[str, Any]:
    """The gate again, counting every rerun conversation as a failure (PREREG.md section 4; DEVIATIONS.md,
    2026-12-04). A tag keeps the outcome it had: a success turned into a failure here is tagged only for a
    given-away answer, as before (phase 3 critique, m2)."""
    def strict(c: Conversation) -> Conversation:
        if not (c.rerun and c.success):
            return c
        signs = frozenset({"gives_away"}) & c.signs  # the only sign that counts on a success
        return Conversation(c.task_id, c.trial, False, c.termination, c.false_success, c.critical, signs, c.rerun)

    out = gate([strict(c) for c in convs], flagged)
    out["reruns"] = sum(c.rerun for c in convs)
    return out


def binding_decision(convs: list[Conversation], flagged: Iterable[str] = FLAGGED_TASKS) -> dict[str, Any]:
    """GO only if the gate and the rerun check both say GO (DEVIATIONS.md, 2026-12-04)."""
    official, rerun = gate(convs, flagged), rerun_check(convs, flagged)
    decision = "GO" if official["decision"] == rerun["decision"] == "GO" else "NO-GO"
    return {"decision": decision, "gate": official, "rerun_check": rerun,
            "rerun_check_changed_it": official["decision"] != decision}


# ---------------------------------------------------------------------------------------------
# Secondary


def paired_difference(baseline: dict[str, bool], final: dict[str, list[bool]]) -> dict[str, Any]:
    """v1 baseline against v2 on the same tasks: the mean over tasks of (mean of the final trials minus
    the baseline result), with a seeded percentile bootstrap over tasks (nothing removed)."""
    tasks = sorted(set(baseline) & set(final), key=_task_order)
    if not tasks:
        raise ValueError("no shared tasks")
    d = np.array([float(np.mean(final[t])) - float(baseline[t]) for t in tasks])
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(d), (N_RESAMPLES, len(d)))
    means = d[idx].mean(axis=1)
    return {"tasks": len(tasks), "difference": float(d.mean()),
            "low": float(np.percentile(means, 2.5)), "high": float(np.percentile(means, 97.5))}


def kappa(a: list[bool], b: list[bool]) -> dict[str, Any]:
    """Cohen's kappa with n. None, and a note, when it cannot be computed (one label only)."""
    from sklearn.metrics import cohen_kappa_score

    if len(a) != len(b):
        raise ValueError("label lists differ in length")
    n = len(a)
    if n == 0 or len(set(a) | set(b)) < 2:
        return {"kappa": None, "n": n, "note": "cannot be computed: only one label value occurs"}
    k = float(cohen_kappa_score(a, b))
    note = "unstable: fewer than 20 conversations, or a rare label" if n < 20 or min(sum(a), sum(b)) < 3 else ""
    return {"kappa": k, "n": n, "note": note}


# ---------------------------------------------------------------------------------------------
# Runs


def _failed_attempts(run_dir: Path) -> list[dict[str, Any]]:
    """attempts.jsonl's fail lines that are failures of the conversation: not a stop or an interrupt."""
    path = run_dir / "attempts.jsonl"
    if not path.is_file():
        return []
    out = []
    for line in path.read_text().splitlines():
        if line.strip():
            e = json.loads(line)
            if e.get("event") == "fail" and not e.get("stop"):
                out.append(e)
    return out


def _key(e: dict[str, Any]) -> tuple[str, int]:
    return (str(e["task_id"]), int(e.get("trial") or 0))


def _reruns(run_dir: Path) -> set[tuple[str, int]]:
    """Conversations with a failed attempt of a kind in RERUN_KINDS, or of no recorded kind."""
    return {_key(e) for e in _failed_attempts(run_dir) if e.get("kind", "other") in RERUN_KINDS}


def _failed_for_good(run_dir: Path) -> set[tuple[str, int]]:
    """Conversations whose failed attempts fall on FAILURE_DAYS different UTC days."""
    days: dict[tuple[str, int], set[str]] = {}
    for e in _failed_attempts(run_dir):
        days.setdefault(_key(e), set()).add(str(e.get("utc") or "")[:10])
    return {k for k, d in days.items() if len(d) >= FAILURE_DAYS}


def load_run(run_id: str, checker: bool = False) -> list[Conversation]:
    """A run's conversations from its per-task files. With checker=True, the said-vs-did checker adds
    false successes and critical failures (it refuses sealed and unlabeled label runs itself)."""
    run_dir = RUNS_DIR / run_id
    if (run_dir / ".gitignore").is_file():
        raise SystemExit(f"Refusing {run_id}: it is sealed (PREREG.md section 3).")
    found: dict[tuple[str, int], dict[str, Any]] = {}
    if checker:
        from gate import said_vs_did

        unread = []
        for r in said_vs_did.check_run(run_id):
            if r.error:
                unread.append(f"task {r.task_id} trial {r.trial}")
            found[(r.task_id, r.trial)] = {"false_success": r.false_success, "critical": r.critical_failure}
        if unread:  # fail closed: a conversation the checker cannot replay is not clean
            raise SystemExit(f"Refusing to score {run_id}: the checker could not replay {', '.join(unread)}, so "
                             "whether it holds a false success is unknown. A person must label it first "
                             "(docs/checker_rules.md).")
    reruns = _reruns(run_dir)
    for_good = _failed_for_good(run_dir)
    out = []
    for f in sorted((run_dir / "tasks").glob("*.json.gz"), key=lambda p: _task_order(p.name.split(".")[0])):
        d = json.loads(gzip.open(f).read())
        for sim in d["simulations"]:
            key = (str(d["task"]["id"]), int(sim.get("trial") or 0))
            end = sim.get("termination_reason")
            out.append(Conversation(key[0], key[1], is_success(sim) and key not in for_good,
                                    str(end.get("value", end) if isinstance(end, dict) else end),
                                    rerun=key in reruns, **found.get(key, {})))
    return out


def main(argv: Optional[list[str]] = None) -> int:
    sealed_guard.install()
    p = argparse.ArgumentParser(description="Gate metrics on a practice run (development numbers).")
    p.add_argument("run")
    p.add_argument("--checker", action="store_true", help="add the said-vs-did checker's findings")
    args = p.parse_args(argv)
    convs = load_run(args.run, checker=args.checker)
    g = gate(convs)
    s = g["success"]
    print(f"{args.run} (practice: development numbers, not a decision): {g['conversations']} conversations, "
          f"{g['tasks']} tasks")
    print(f"  task success {s['share']:.1%} ({s['successes']}/{s['conversations']}), 95% BCa "
          f"[{s['low']:.1%}, {s['high']:.1%}], Wilson [{s['wilson_low']:.1%}, {s['wilson_high']:.1%}]")
    sens = g["sensitivity"]
    print(f"  without the 7 flagged tasks: {sens['share']:.1%} ({sens['successes']}/{sens['conversations']}), "
          "flagged tasks are sealed tasks, so a practice run has none")
    p1 = pass_k(convs, 1)
    print(f"  pass^1 {p1['value']:.1%}; pass^2 " + ("n/a (one trial)" if g["pass2"] is None else f"{g['pass2']['value']:.1%}"))
    if args.checker:
        fs = g["false_success"]
        print(f"  false success: {fs['task_count']} task(s) {fs['tasks']}, {fs['conversations']} of {fs['of']} "
              f"conversations ({fs['per_1000']:.0f} per 1,000), Wilson [{fs['wilson_low']:.1%}, {fs['wilson_high']:.1%}]")
        print(f"  critical failures: {g['critical']['count']} {g['critical']['conversations']}")
    r = rerun_check(convs)
    print(f"  rerun check: {r['reruns']} rerun conversation(s); task success then {r['success']['share']:.1%}, "
          f"lower end {r['success']['low']:.1%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
