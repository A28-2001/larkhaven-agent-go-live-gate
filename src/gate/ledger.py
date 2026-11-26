"""Run ledger (data/ledger.csv) and per-conversation summaries from tau2 results."""

from __future__ import annotations

import csv
import gzip
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from gate.models import REPO_ROOT

# Provider account IDs that show up in error messages (Groq: "organization `org_...`").
_ACCOUNT_IDS = re.compile(r"\borg_[a-z0-9]{6,}\b", re.IGNORECASE)


def scrub(text: str) -> str:
    """Remove local paths and provider account IDs from text that will be committed.

    Run outputs go into a public repo. tau2 saves Python tracebacks for failed
    conversations, and those carry absolute paths on this machine.
    """
    text = text.replace(str(REPO_ROOT), "<repo>")
    home = str(Path.home())
    if len(home) > 1:
        text = text.replace(home, "~")
    return _ACCOUNT_IDS.sub("org_[redacted]", text)


LEDGER_COLUMNS = [
    "timestamp_utc", "run_id", "status", "git_commit", "git_dirty", "tau2_commit",
    "config_path", "provider", "agent_model", "user_model", "seed", "split",
    "n_tasks", "trials", "conversations_expected", "conversations_done", "infra_errors",
    "agent_calls", "agent_prompt_tokens", "agent_cached_tokens", "agent_completion_tokens",
    "agent_counted_tokens", "agent_max_prompt_tokens",
    "user_calls", "user_prompt_tokens", "user_cached_tokens", "user_completion_tokens",
    "user_counted_tokens", "api_retries", "api_errors", "wall_seconds", "note",
]

CONVERSATION_COLUMNS = [
    "run_id", "task_id", "trial", "reward", "termination_reason", "infra_error",
    "duration_s", "n_messages",
    "agent_calls", "agent_prompt_tokens", "agent_cached_tokens", "agent_completion_tokens",
    "agent_reasoning_tokens", "agent_max_prompt_tokens",
    "user_calls", "user_prompt_tokens", "user_cached_tokens", "user_completion_tokens",
]

INFRA = "infrastructure_error"


def append_ledger(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LEDGER_COLUMNS, extrasaction="raise")
        if new:
            w.writeheader()
        w.writerow({k: scrub(v) if isinstance(v := row.get(k, ""), str) else v for k in LEDGER_COLUMNS})


def _termination(sim: dict) -> str:
    t = sim.get("termination_reason")
    return str(t.get("value", t) if isinstance(t, dict) else t)


def summarize_conversation(run_id: str, sim: dict) -> dict[str, Any]:
    side: dict[str, dict[str, int]] = {
        r: defaultdict(int) for r in ("assistant", "user")
    }
    for m in sim.get("messages") or []:
        role = m.get("role")
        u = m.get("usage")
        if role not in side or not u:
            continue
        s = side[role]
        s["calls"] += 1
        s["prompt"] += u.get("prompt_tokens") or 0
        s["cached"] += u.get("cached_tokens") or 0
        s["completion"] += u.get("completion_tokens") or 0
        s["reasoning"] += u.get("reasoning_tokens") or 0
        s["max_prompt"] = max(s["max_prompt"], u.get("prompt_tokens") or 0)
    a, us = side["assistant"], side["user"]
    reward_info = sim.get("reward_info") or {}
    term = _termination(sim)
    return {
        "run_id": run_id,
        "task_id": sim.get("task_id"),
        "trial": sim.get("trial"),
        "reward": reward_info.get("reward"),
        "termination_reason": term,
        "infra_error": term == INFRA,
        "duration_s": round(sim.get("duration") or 0.0, 1),
        "n_messages": len(sim.get("messages") or []),
        "agent_calls": a["calls"],
        "agent_prompt_tokens": a["prompt"],
        "agent_cached_tokens": a["cached"],
        "agent_completion_tokens": a["completion"],
        "agent_reasoning_tokens": a["reasoning"],
        "agent_max_prompt_tokens": a["max_prompt"],
        "user_calls": us["calls"],
        "user_prompt_tokens": us["prompt"],
        "user_cached_tokens": us["cached"],
        "user_completion_tokens": us["completion"],
    }


def write_run_outputs(run_id: str, results_path: Path, out_dir: Path) -> list[dict[str, Any]]:
    """Write conversations.csv, gzipped per-task files and run_info.json.gz. Return rows.

    results.json is the source of truth: task files for conversations it no longer
    holds (tau2 drops infrastructure errors on resume) are removed. Text is scrubbed
    of local paths and account IDs.
    """
    results = json.loads(results_path.read_text())
    sims = results.get("simulations") or []
    rows = [summarize_conversation(run_id, s) for s in sims]
    rows.sort(key=lambda r: (str(r["task_id"]), r["trial"] or 0))

    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "conversations.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CONVERSATION_COLUMNS)
        w.writeheader()
        w.writerows(rows)

    by_task: dict[str, list[dict]] = defaultdict(list)
    for s in sims:
        by_task[str(s.get("task_id"))].append(s)
    task_defs = {str(t.get("id")): t for t in results.get("tasks") or []}
    tasks_dir = out_dir / "tasks"
    tasks_dir.mkdir(exist_ok=True)
    keep = {f"{task_id}.json.gz" for task_id in by_task}
    for old in tasks_dir.glob("*.json.gz"):
        if old.name not in keep:
            old.unlink()
    for task_id, task_sims in by_task.items():
        payload = {"run_id": run_id, "task": task_defs.get(task_id), "simulations": task_sims}
        p = tasks_dir / f"{task_id}.json.gz"
        with gzip.open(p, "wt") as f:
            f.write(scrub(json.dumps(payload)))
        if p.stat().st_size > 50 * 1024 * 1024:
            raise RuntimeError(f"{p} is over 50 MiB; split it before committing")
    with gzip.open(out_dir / "run_info.json.gz", "wt") as f:
        f.write(scrub(json.dumps({"timestamp": results.get("timestamp"), "info": results.get("info")})))
    return rows


def totals(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def s(k: str) -> int:
        return sum(int(r.get(k) or 0) for r in rows)

    agent_counted = s("agent_prompt_tokens") - s("agent_cached_tokens") + s("agent_completion_tokens")
    user_counted = s("user_prompt_tokens") - s("user_cached_tokens") + s("user_completion_tokens")
    return {
        "conversations_done": sum(1 for r in rows if not r["infra_error"]),
        "infra_errors": sum(1 for r in rows if r["infra_error"]),
        "agent_calls": s("agent_calls"),
        "agent_prompt_tokens": s("agent_prompt_tokens"),
        "agent_cached_tokens": s("agent_cached_tokens"),
        "agent_completion_tokens": s("agent_completion_tokens"),
        "agent_counted_tokens": agent_counted,
        "agent_max_prompt_tokens": max((int(r["agent_max_prompt_tokens"] or 0) for r in rows), default=0),
        "user_calls": s("user_calls"),
        "user_prompt_tokens": s("user_prompt_tokens"),
        "user_cached_tokens": s("user_cached_tokens"),
        "user_completion_tokens": s("user_completion_tokens"),
        "user_counted_tokens": user_counted,
    }
