"""Run ledger (data/ledger.csv) and per-conversation summaries from tau2 results."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import re
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from gate.models import REPO_ROOT

# Provider account IDs that show up in error messages (Groq: "organization `org_...`").
_ACCOUNT_IDS = re.compile(r"\borg_[a-z0-9]{6,}\b", re.IGNORECASE)
# Google Cloud project numbers in Gemini errors: "project N", "projects/N", "project_number:N",
# "?project=N" and "containerInfo": "N". Task files hold them JSON-escaped (\"containerInfo\": \"N\").
_GOOGLE_PROJECTS = re.compile(r'(?i)(projects/|project_number:\s*|\bproject[ =:]\s*|containerinfo\\*"?\s*:\s*\\*")\d{6,}')
# Local paths that are not under the repo or this user's home folder.
_OTHER_PATHS = [(re.compile(r"/Users/[^/\s\"'\\]+"), "~"),
                (re.compile(r"(?:/private)?/var/folders/[^\s\"'\\]+"), "<tmp>"),
                (re.compile(r"/private/tmp/[^\s\"'\\]+"), "<tmp>")]
# API keys. LiteLLM sends the Gemini key in the request URL (`?key=...`). When a request fails, the
# HTTP error carries that URL, and tau2 saves the traceback with the failed conversation.
_KEY_PARAMS = re.compile(r"(?i)([?&](?:key|api_key|access_token)=)[^&\s'\"\\]+")
_KEY_FIELDS = re.compile(
    r"(?i)((?:x-goog-api-key|api[-_]key|authorization)[\"']?\s*[:=]\s*[\"']?(?:bearer\s+)?)[^\s'\"\\,}]+")
_KEY_SHAPES = re.compile(r"AIza[0-9A-Za-z_\-]{30,}|gsk_[A-Za-z0-9]{20,}|nvapi-[A-Za-z0-9_\-]{20,}")


def redact_keys(text: str) -> str:
    """Replace API keys with [redacted]: the values of *_API_KEY and *_TOKEN variables, and known key shapes."""
    for name, value in os.environ.items():
        if name.endswith(("_API_KEY", "_TOKEN")) and len(value) >= 8:
            text = text.replace(value, "[redacted]")
    text = _KEY_PARAMS.sub(r"\1[redacted]", text)
    text = _KEY_FIELDS.sub(r"\1[redacted]", text)
    return _KEY_SHAPES.sub("[redacted]", text)


def scrub(text: str) -> str:
    """Remove API keys, local paths and provider account IDs from text that will be committed.

    Run outputs go into a public repo. tau2 saves Python tracebacks for failed
    conversations, and those carry absolute paths on this machine and, for Gemini, the key and the
    Google Cloud project number.
    """
    text = redact_keys(text)
    text = text.replace(str(REPO_ROOT), "<repo>")
    home = str(Path.home())
    if len(home) > 1:
        text = text.replace(home, "~")
    for pattern, replacement in _OTHER_PATHS:
        text = pattern.sub(replacement, text)
    text = _GOOGLE_PROJECTS.sub(r"\1[redacted]", text)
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
    rows.sort(key=lambda r: (*_numeric(str(r["task_id"])), r["trial"] or 0))  # numeric: 12 before 100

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
    fingerprints: dict[str, str] = {}
    for task_id, task_sims in by_task.items():
        payload = {"run_id": run_id, "task": task_defs.get(task_id), "simulations": task_sims}
        text = scrub(json.dumps(payload))
        p = tasks_dir / f"{task_id}.json.gz"
        with gzip.open(p, "wt", encoding="utf-8") as f:
            f.write(text)
        if p.stat().st_size > 50 * 1024 * 1024:
            raise RuntimeError(f"{p} is over 50 MiB; split it before committing")
        fingerprints[f"tasks/{p.name}"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
    # Per-task scores are fingerprinted too: a sealed run keeps them out of git until the final run.
    fingerprints["conversations.csv"] = hashlib.sha256((out_dir / "conversations.csv").read_bytes()).hexdigest()
    for log in (INFRA_LOG, ATTEMPTS):
        if (out_dir / log).exists():
            fingerprints[log] = hashlib.sha256((out_dir / log).read_bytes()).hexdigest()
    write_fingerprints(out_dir, fingerprints)
    with gzip.open(out_dir / "run_info.json.gz", "wt") as f:
        f.write(scrub(json.dumps({"timestamp": results.get("timestamp"), "info": results.get("info")})))
    return rows


FINGERPRINTS = "tasks.sha256"
SCORE = "score.json"
INFRA_LOG = "infra_log.jsonl"
ATTEMPTS = "attempts.jsonl"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def append_attempt(out_dir: Path, entry: dict[str, Any]) -> None:
    """Add one failed or interrupted attempt of a conversation to attempts.jsonl (PREREG.md section 4).

    tau2 retries a conversation inside a run and saves only its last failure, so the runner logs
    each attempt as it fails. The rerun check counts every conversation that has a line here.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / ATTEMPTS).open("a") as f:
        f.write(json.dumps(entry) + "\n")


def append_infra_log(results_path: Path, out_dir: Path) -> int:
    """Add every conversation that ended as an infrastructure error to infra_log.jsonl. Returns lines added.

    tau2 drops these conversations from results.json when a run resumes, and reruns them. The log
    keeps them, for the rerun check in PREREG.md section 4: the gate again, with every conversation
    that ever ended this way counted as a failure. Each tau2 attempt has its own id, so an attempt
    is logged once however often this runs.
    """
    if not results_path.exists():
        return 0
    sims = json.loads(results_path.read_text()).get("simulations") or []
    path = out_dir / INFRA_LOG
    seen = set()
    if path.exists():
        seen = {json.loads(line)["id"] for line in path.read_text().splitlines() if line.strip()}
    new = []
    for s in sims:
        if _termination(s) != INFRA or s.get("id") in seen:
            continue
        info = s.get("info") or {}
        new.append({"id": s.get("id"), "logged_utc": utc_now(), "task_id": str(s.get("task_id")),
                    "trial": s.get("trial"), "error_type": info.get("error_type"),
                    "error": scrub(str(info.get("error") or ""))[:300]})
    if new:
        out_dir.mkdir(parents=True, exist_ok=True)
        with path.open("a") as f:
            for entry in new:
                f.write(json.dumps(entry) + "\n")
    return len(new)


def write_score(run_id: str, rows: list[dict[str, Any]], out_dir: Path, expected: int) -> None:
    """score.json: the overall result of a finished sealed baseline, its only score before the final run.

    Success follows tau2: a reward of 1. A conversation that never finished counts as a failure
    (PREREG.md section 4), so the share is over every expected conversation.
    """
    finished = [r for r in rows if not r["infra_error"]]
    successes = sum(1 for r in finished if float(r["reward"] or 0) == 1.0)
    (out_dir / SCORE).write_text(json.dumps({
        "run_id": run_id,
        "conversations": expected,
        "successes": successes,
        "success_rate": successes / expected if expected else None,
        "never_finished_counted_as_failures": expected - len(finished),
    }, indent=2) + "\n")


def write_fingerprints(out_dir: Path, fingerprints: dict[str, str]) -> None:
    """Write tasks.sha256: the SHA-256 of each task file's uncompressed JSON, and of conversations.csv.

    It lets sealed conversations (the v1 baseline) stay out of git until the final run is
    done while this file is committed with the scores, so the files cannot be swapped later.
    Check by hand with: gzip -dc <run_dir>/tasks/<file> | shasum -a 256 (conversations.csv: shasum -a 256)
    """
    lines = ["# SHA-256 of each task file's uncompressed JSON, and of conversations.csv. "
             "Check: python -m gate.ledger verify <run_dir> --ref <commit>"]
    lines += [f"{digest}  {name}" for name, digest in sorted(fingerprints.items(), key=lambda kv: _numeric(kv[0]))]
    (out_dir / FINGERPRINTS).write_text("\n".join(lines) + "\n")


def _numeric(name: str) -> tuple[int, str]:
    stem = Path(name).name.split(".", 1)[0]
    return (int(stem), name) if stem.isdigit() else (10**9, name)


def _committed_fingerprints(run_dir: Path, ref: str) -> str:
    """tasks.sha256 as committed at `ref` in the git repo that holds run_dir."""
    import subprocess

    top = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=run_dir,
                         capture_output=True, text=True, check=True).stdout.strip()
    rel = (run_dir / FINGERPRINTS).resolve().relative_to(Path(top).resolve()).as_posix()
    shown = subprocess.run(["git", "show", f"{ref}:{rel}"], cwd=top, capture_output=True, text=True, check=False)
    if shown.returncode != 0:
        raise SystemExit(f"{rel} is not committed at {ref}")
    return shown.stdout


def verify_fingerprints(run_dir: Path, ref: str | None = None) -> list[str]:
    """Task files that are missing or no longer match their fingerprints. Empty means all match.

    With `ref` (a commit or tag), the fingerprints come from git at that ref, not from the
    working tree. Rerunning the runner rewrites the local tasks.sha256, so only the committed
    copy proves the files were not swapped after the scores were published.
    """
    text = _committed_fingerprints(run_dir, ref) if ref else (run_dir / FINGERPRINTS).read_text()
    bad = []
    for line in text.splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        digest, name = line.split(maxsplit=1)
        p = run_dir / name
        if not p.exists():
            bad.append(name)
            continue
        content = gzip.decompress(p.read_bytes()) if name.endswith(".gz") else p.read_bytes()
        if hashlib.sha256(content).hexdigest() != digest:
            bad.append(name)
    return bad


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


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Check a run's task files against its tasks.sha256.")
    p.add_argument("command", choices=["verify"])
    p.add_argument("run_dir", type=Path)
    p.add_argument("--ref", help="Compare with tasks.sha256 as committed at this commit or tag.")
    args = p.parse_args(argv)
    bad = verify_fingerprints(args.run_dir, args.ref)
    if bad:
        print(f"{len(bad)} file(s) missing or changed: {', '.join(bad)}")
        return 1
    where = f"as committed at {args.ref}" if args.ref else "(working tree copy)"
    print(f"All task files in {args.run_dir} match {FINGERPRINTS} {where}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
