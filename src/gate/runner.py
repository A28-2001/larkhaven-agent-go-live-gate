"""Run tau2 retail conversations from a YAML config.

    uv run python -m gate.runner configs/<run_id>.yaml --dry-run   # plan only, no API calls
    uv run python -m gate.runner configs/<run_id>.yaml             # run (resumable)

Rerunning the same command resumes: finished conversations are skipped and failed ones
are retried. Every real run writes configs/<run_id>.resolved.yaml, data/runs/<run_id>/
and one row in data/ledger.csv.

Scoring is tau2's `env` evaluation type only (database end state), so no LLM judge is
called during a run. NL assertions are scored later with a free judge (SPEC.md section 7).
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Literal, Optional

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

from gate import ledger
from gate.models import REPO_ROOT, check_free, load_free_models

TAU2_DIR = REPO_ROOT / "tau2"
TAU2_PINNED = "768f3d8fe8528b4f32a5096f9ed008ae50f48ead"
RUNS_DIR = REPO_ROOT / "data" / "runs"
LEDGER_PATH = REPO_ROOT / "data" / "ledger.csv"
DEFAULT_POLICY = "tau2/data/tau2/domains/retail/policy.md"

PROVIDER_KEYS = {
    "groq": "GROQ_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "nvidia_nim": "NVIDIA_NIM_API_KEY",
    "mistral": "MISTRAL_API_KEY",
}

# From tau2's own published retail run (gpt-4.1 agent and user, 456 conversations):
# tau2/data/tau2/results/final/gpt-4.1-2025-04-14_retail_default_gpt-4.1-2025-04-14_4trials.json
# Not our models. Used only until a real run of the same model exists in the ledger.
# See docs/limits.md, "What a host must handle".
PUBLISHED = {
    "agent": {"tokens_per_conv": 57_118, "calls_per_conv": 12, "max_request": 10_575},
    "user": {"tokens_per_conv": 5_780, "calls_per_conv": 7, "max_request": 3_071},
}
# Our models use other tokenizers. The published numbers are scaled by the model's measured
# `tokenizer_ratio` in configs/free_models.yaml, or by this default when it is not measured yet.
DEFAULT_TOKENIZER_RATIO = 1.3
# Warn when the largest expected request comes this close to a per-minute token cap.
NEAR_CAP = 0.9


class ModelSpec(BaseModel):
    model: str
    args: dict[str, Any] = Field(default_factory=dict)

    @property
    def provider(self) -> str:
        return self.model.split("/", 1)[0]


class RunSpec(BaseModel):
    run_id: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]*$")
    purpose: str
    split: Literal["train", "test"]
    task_ids: Optional[list[str]] = None
    num_tasks: Optional[int] = Field(default=None, ge=1)
    trials: int = Field(default=1, ge=1, le=4)
    seed: int = 300
    agent: ModelSpec
    user: ModelSpec
    max_concurrency: int = Field(default=1, ge=1, le=2)
    max_steps: int = 200
    max_errors: int = 10
    max_retries: int = Field(default=2, ge=0)
    retry_delay: float = 30.0
    policy_file: str = DEFAULT_POLICY

    @field_validator("task_ids")
    @classmethod
    def _ids_as_str(cls, v: Optional[list]) -> Optional[list[str]]:
        return [str(x) for x in v] if v is not None else None

    @model_validator(mode="after")
    def _one_selector(self) -> "RunSpec":
        if self.task_ids is not None and self.num_tasks is not None:
            raise ValueError("Set task_ids or num_tasks, not both")
        return self

    @model_validator(mode="after")
    def _one_provider(self) -> "RunSpec":
        # SPEC.md section 3: never mix providers inside a run.
        if self.agent.provider != self.user.provider:
            raise ValueError(
                f"Agent ({self.agent.provider}) and user ({self.user.provider}) must use one provider per run"
            )
        return self

    def model_ids(self) -> list[str]:
        return [self.agent.model, self.user.model]


def load_spec(path: Path) -> RunSpec:
    spec = RunSpec.model_validate(yaml.safe_load(path.read_text()))
    if path.stem != spec.run_id:
        raise ValueError(f"run_id {spec.run_id!r} must match the file name {path.name!r}")
    return spec


# --------------------------------------------------------------------------- git


def _git(*args: str, cwd: Path = REPO_ROOT) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, capture_output=True, text=True, check=False
    ).stdout.strip()


def git_state() -> dict[str, Any]:
    dirty = _git("status", "--porcelain", "--untracked-files=no", "--", ".", ":(exclude)data")
    return {
        "git_commit": _git("rev-parse", "HEAD") or "none",
        "git_dirty": bool(dirty),
        "tau2_commit": _git("rev-parse", "HEAD", cwd=TAU2_DIR),
    }


def check_test_guard(confirm_test: bool, state: dict[str, Any]) -> None:
    """The test split only runs after the prereg tag, from a clean tree, when asked."""
    if not _git("tag", "--list", "prereg"):
        raise SystemExit("Refusing a test-split run: the `prereg` tag does not exist yet.")
    ok = subprocess.run(
        ["git", "merge-base", "--is-ancestor", "prereg", "HEAD"], cwd=REPO_ROOT, check=False
    ).returncode == 0
    if not ok:
        raise SystemExit("Refusing a test-split run: HEAD does not descend from `prereg`.")
    if state["git_dirty"]:
        raise SystemExit("Refusing a test-split run: commit your changes first.")
    if not confirm_test:
        raise SystemExit("Test-split runs need --confirm-test. Read SPEC.md section 2, rule 4.")


# --------------------------------------------------------------------------- tau2


def build_tau2_config(spec: RunSpec):
    from tau2.data_model.simulation import TextRunConfig

    # num_retries=0: LiteLLM's own sync retries do not wait. gate.llm_patch backs off instead.
    return TextRunConfig(
        domain="retail",
        task_split_name=spec.split,
        task_ids=spec.task_ids,
        num_tasks=spec.num_tasks,
        agent="llm_agent",
        llm_agent=spec.agent.model,
        llm_args_agent={**spec.agent.args, "num_retries": 0},
        user="user_simulator",
        llm_user=spec.user.model,
        llm_args_user={**spec.user.args, "num_retries": 0},
        num_trials=spec.trials,
        max_steps=spec.max_steps,
        max_errors=spec.max_errors,
        max_concurrency=spec.max_concurrency,
        seed=spec.seed,
        max_retries=spec.max_retries,
        retry_delay=spec.retry_delay,
        auto_resume=True,
        auto_review=False,
        hallucination_retries=0,
        communicate_scoring={"scorer": "substring"},
        save_to=spec.run_id,
    )


def resolve_tasks(tau2_config) -> list:
    from tau2.runner.batch import _load_run_tasks  # pinned tau2; private but stable here

    return _load_run_tasks(tau2_config)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolved_record(spec: RunSpec, task_ids: list[str], state: dict[str, Any]) -> dict[str, Any]:
    policy = REPO_ROOT / spec.policy_file
    return {
        "run_id": spec.run_id,
        "purpose": spec.purpose,
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "git_commit": state["git_commit"],
        "git_dirty": state["git_dirty"],
        "tau2_commit": state["tau2_commit"],
        "domain": "retail",
        "split": spec.split,
        "task_ids": task_ids,
        "trials": spec.trials,
        "seed": spec.seed,
        "agent": {"model": spec.agent.model, "args": spec.agent.args, "provider": spec.agent.provider},
        "user": {"model": spec.user.model, "args": spec.user.args, "provider": spec.user.provider},
        "temperature": {"agent": spec.agent.args.get("temperature"), "user": spec.user.args.get("temperature")},
        "max_steps": spec.max_steps,
        "max_errors": spec.max_errors,
        "max_concurrency": spec.max_concurrency,
        "policy_file": spec.policy_file,
        "policy_sha256": sha256(policy),
        "evaluation": "tau2 env evaluation type (database end state only)",
        "communicate_scorer": "substring (no LLM)",
        "patches": "gate.llm_patch: backoff, quota stop, cached-token usage",
    }


SAME_RUN_KEYS = ("tau2_commit", "split", "task_ids", "trials", "seed", "agent", "user",
                 "max_steps", "max_errors", "policy_sha256")


def check_resume_matches(path: Path, new: dict[str, Any]) -> None:
    old = yaml.safe_load(path.read_text())
    diff = [k for k in SAME_RUN_KEYS if old.get(k) != new.get(k)]
    if diff:
        raise SystemExit(
            f"{path.name} already exists with different {', '.join(diff)}. "
            "Use a new run_id for a changed setup."
        )


# --------------------------------------------------------------------------- plan


def history_per_conversation(role: str, spec: RunSpec, limits: dict[str, Any]) -> Optional[dict[str, Any]]:
    """Tokens and calls per conversation from the latest earlier run of the same agent and user models.

    The latest run, not an average over all runs: it reflects the current setup (for example,
    smoke-gemma's conversations were cut short by a simulator problem fixed in smoke-gemma-2).
    Tokens are those the per-minute cap counts: input tokens, plus output when the model's
    `tpm_counts` is "total". Cached input counts unless `cached_tokens_count_toward_limits` is false.
    """
    import csv

    if not LEDGER_PATH.exists():
        return None
    latest = None
    with LEDGER_PATH.open() as f:
        for row in csv.DictReader(f):
            if (row["agent_model"] == spec.agent.model and row["user_model"] == spec.user.model
                    and int(row["conversations_done"] or 0) > 0):
                latest = row
    if latest is None:
        return None
    convs = int(latest["conversations_done"])
    tokens = int(latest[f"{role}_prompt_tokens"] or 0)
    if limits.get("cached_tokens_count_toward_limits") is False:
        tokens -= int(latest[f"{role}_cached_tokens"] or 0)
    if limits.get("tpm_counts") == "total":
        tokens += int(latest[f"{role}_completion_tokens"] or 0)
    out: dict[str, Any] = {
        "run_id": latest["run_id"],
        "tokens_per_conv": tokens / convs,
        "calls_per_conv": int(latest[f"{role}_calls"] or 0) / convs,
    }
    if role == "agent" and latest.get("agent_max_prompt_tokens"):
        out["max_request"] = int(latest["agent_max_prompt_tokens"])
    return out


def fit_to_limits(todo: int, tokens_per_conv: float, calls_per_conv: float,
                  max_request: float, limits: dict[str, Any]) -> dict[str, Any]:
    """How a run fits one model's free-tier limits. None means the limit is not known yet.

    Assumes one conversation at a time, as the runner does by default.
    """
    rpm, tpm, rpd, tpd = (limits.get(k) for k in ("rpm", "tpm", "rpd", "tpd"))
    minutes = [x for x in (calls_per_conv / rpm if rpm else None,
                           tokens_per_conv / tpm if tpm else None) if x is not None]
    minutes_per_conv = max(minutes) if minutes else None
    per_day = [x for x in (rpd / calls_per_conv if rpd else None,
                           tpd / tokens_per_conv if tpd else None,
                           1440 / minutes_per_conv if minutes_per_conv else None) if x is not None]
    conv_per_day = min(per_day) if per_day else None
    warnings = []
    if tpm and max_request > tpm:
        warnings.append(
            f"largest expected request (~{max_request:,.0f} tokens) is over the {tpm:,} tokens-per-minute "
            "cap; such requests can never pass (as on Groq)"
        )
    elif tpm and max_request > NEAR_CAP * tpm:
        warnings.append(
            f"largest expected request (~{max_request:,.0f} tokens) is within {1 - NEAR_CAP:.0%} of the "
            f"{tpm:,} tokens-per-minute cap; a long conversation could go over it"
        )
    missing = [k for k, v in (("rpm", rpm), ("tpm", tpm), ("rpd", rpd)) if not v]
    return {
        "minutes_per_conv": minutes_per_conv,
        "conv_per_day": conv_per_day,
        "days": todo / conv_per_day if conv_per_day else None,
        "warnings": warnings,
        "missing": missing,
    }


def print_plan(spec: RunSpec, task_ids: list[str], done: int) -> None:
    n = len(task_ids) * spec.trials
    todo = max(0, n - done)
    free = load_free_models()
    print(f"Run {spec.run_id} ({spec.purpose})")
    print(f"  split={spec.split} tasks={len(task_ids)} trials={spec.trials} conversations={n} "
          f"already done={done} to run={todo}")
    print(f"  task ids: {', '.join(task_ids)}")
    print(f"  agent: {spec.agent.model} {spec.agent.args}")
    print(f"  user:  {spec.user.model} {spec.user.args}")
    print(f"  concurrency={spec.max_concurrency} max_steps={spec.max_steps} seed={spec.seed}")
    for role, m in (("agent", spec.agent), ("user", spec.user)):
        limits = free.get(m.model) or {}
        ratio = limits.get("tokenizer_ratio") or DEFAULT_TOKENIZER_RATIO
        published = {
            "tokens_per_conv": PUBLISHED[role]["tokens_per_conv"] * ratio,
            "calls_per_conv": PUBLISHED[role]["calls_per_conv"],
            "max_request": PUBLISHED[role]["max_request"] * ratio,
        }
        measured = history_per_conversation(role, spec, limits)
        est = dict(published)
        if measured:
            est["tokens_per_conv"] = measured["tokens_per_conv"]
            est["calls_per_conv"] = measured["calls_per_conv"]
            # A few conversations understate the largest request, so keep the larger of the two.
            est["max_request"] = max(published["max_request"], measured.get("max_request", 0))
        source = "measured" if limits.get("tokenizer_ratio") else "assumed"
        label = (f"measured in run {measured['run_id']}" if measured
                 else f"tau2's published gpt-4.1 run x {ratio} tokenizer ratio ({source}), not this model")
        total_calls = todo * est["calls_per_conv"]
        total_tokens = todo * est["tokens_per_conv"]
        print(f"  {role}: ~{est['calls_per_conv']:.0f} calls and ~{est['tokens_per_conv']:,.0f} tokens per "
              f"conversation ({label}); this run ~{total_calls:,.0f} calls, ~{total_tokens:,.0f} tokens")
        fit = fit_to_limits(todo, est["tokens_per_conv"], est["calls_per_conv"], est["max_request"], limits)
        if fit["minutes_per_conv"] is not None:
            print(f"    free limits allow ~{fit['minutes_per_conv']:.1f} min per conversation, "
                  f"~{fit['conv_per_day']:.0f} conversations a day, ~{fit['days']:.1f} day(s) for this run")
        for w in fit["warnings"]:
            print(f"    WARNING: {w}")
        if fit["missing"]:
            print(f"    limits not filled in configs/free_models.yaml: {', '.join(fit['missing'])}")


def done_conversations(results_path: Path) -> int:
    if not results_path.exists():
        return 0
    import json

    sims = json.loads(results_path.read_text()).get("simulations") or []
    return sum(1 for s in sims if ledger._termination(s) != ledger.INFRA)


def check_keys(spec: RunSpec) -> None:
    missing = sorted({PROVIDER_KEYS.get(m.provider, f"<key for {m.provider}>")
                      for m in (spec.agent, spec.user)
                      if not os.environ.get(PROVIDER_KEYS.get(m.provider, ""))})
    if missing:
        raise SystemExit(f"Missing in .env: {', '.join(missing)} (names only; values never printed)")


# --------------------------------------------------------------------------- main


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("config", type=Path)
    p.add_argument("--dry-run", action="store_true", help="Print the plan. No API calls, no writes.")
    p.add_argument("--confirm-test", action="store_true", help="Required for test-split runs.")
    p.add_argument("--allow-dirty", action="store_true",
                   help="Train split only: allow uncommitted changes (recorded in the ledger).")
    args = p.parse_args(argv)

    spec = load_spec(args.config)
    check_free(spec.model_ids())
    state = git_state()
    if state["tau2_commit"] != TAU2_PINNED:
        raise SystemExit(f"tau2 is at {state['tau2_commit'][:7]}, expected pinned {TAU2_PINNED[:7]}")

    tau2_config = build_tau2_config(spec)
    task_ids = [str(t.id) for t in resolve_tasks(tau2_config)]
    run_dir = RUNS_DIR / spec.run_id
    results_path = run_dir / "results.json"
    print_plan(spec, task_ids, done_conversations(results_path))
    if args.dry_run:
        return 0

    if spec.split == "test":
        check_test_guard(args.confirm_test, state)
    elif state["git_dirty"] and not args.allow_dirty:
        raise SystemExit("Uncommitted changes. Commit first, or pass --allow-dirty for a train run.")

    from dotenv import load_dotenv

    env_file = REPO_ROOT / ".env"
    if env_file.exists():
        # override=True: a key in .env wins over an old one exported in the shell.
        load_dotenv(env_file, override=True)
    else:
        print("No .env file found. Using API keys from the shell environment.")
    check_keys(spec)

    record = resolved_record(spec, task_ids, state)
    resolved_path = REPO_ROOT / "configs" / f"{spec.run_id}.resolved.yaml"
    if resolved_path.exists():
        check_resume_matches(resolved_path, record)
    else:
        resolved_path.write_text(yaml.safe_dump(record, sort_keys=False))

    from gate import llm_patch

    llm_patch.install()
    from tau2.evaluator.evaluator import EvaluationType
    from tau2.runner.batch import run_tasks
    from tau2.utils.errors import NonRetryableError

    tasks = resolve_tasks(tau2_config)
    run_dir.mkdir(parents=True, exist_ok=True)
    status, note = "complete", ""
    start = time.time()
    try:
        run_tasks(
            tau2_config,
            tasks,
            save_path=results_path,
            save_dir=run_dir / "work",
            evaluation_type=EvaluationType.ENV,
        )
    except NonRetryableError as e:
        status, note = "quota_stop", str(e)[:300]
    except KeyboardInterrupt:
        status, note = "interrupted", "Ctrl+C"
    except Exception as e:  # noqa: BLE001
        status, note = "crashed", f"{type(e).__name__}: {str(e)[:250]}"
        raise
    finally:
        wall = round(time.time() - start, 1)
        rows = ledger.write_run_outputs(spec.run_id, results_path, run_dir) if results_path.exists() else []
        tot = ledger.totals(rows)
        expected = len(task_ids) * spec.trials
        if status == "complete" and (tot.get("conversations_done", 0) < expected or tot.get("infra_errors")):
            status = "incomplete"
        stats = dict(llm_patch.STATS)
        run_dir.mkdir(parents=True, exist_ok=True)
        with (run_dir / "api_stats.jsonl").open("a") as f:  # one line per invocation, by error kind
            f.write(json.dumps({"timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                                "status": status, "stats": stats}) + "\n")
        ledger.append_ledger(LEDGER_PATH, {
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "run_id": spec.run_id, "status": status, **state,
            "config_path": str(args.config), "provider": spec.agent.provider,
            "agent_model": spec.agent.model, "user_model": spec.user.model, "seed": spec.seed,
            "split": spec.split, "n_tasks": len(task_ids), "trials": spec.trials,
            "conversations_expected": expected, **tot,
            "api_retries": stats.get("api_retries", 0),
            "api_errors": sum(v for k, v in stats.items() if k.startswith("api_error_")),
            "wall_seconds": wall, "note": note,
        })
        print(f"\n{spec.run_id}: {status}. {tot.get('conversations_done', 0)}/{expected} conversations, "
              f"{tot.get('infra_errors', 0)} infrastructure errors. Ledger: data/ledger.csv")
        kinds = {k.removeprefix("api_error_"): v for k, v in stats.items() if k.startswith("api_error_")}
        if kinds:
            print(f"API errors by kind: {kinds}. Retries: {stats.get('api_retries', 0)}.")
        if status in ("quota_stop", "incomplete", "interrupted"):
            print("Rerun the same command to resume (after the quota resets, if it was a quota stop).")
        if note:
            print(f"Note: {note}")
    return 0 if status == "complete" else 1


if __name__ == "__main__":
    sys.exit(main())
