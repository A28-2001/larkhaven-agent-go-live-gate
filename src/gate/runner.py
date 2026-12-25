"""Run tau2 retail conversations from a YAML config.

    uv run python -m gate.runner configs/<run_id>.yaml --dry-run   # plan only, no API calls
    uv run python -m gate.runner configs/<run_id>.yaml             # run (resumable)

Rerunning the same command resumes: finished conversations are skipped and failed ones
are retried. Every real run writes configs/<run_id>.resolved.yaml, data/runs/<run_id>/
and one row in data/ledger.csv.

Scoring is tau2's `env` evaluation type only (database end state), so no LLM judge is
called during a run. NL assertions are scored later with a free judge (SPEC.md section 7).

The agent reads the config's `policy_file` (gate.policy_patch). After the run, every
finished conversation's saved policy is checked against that file.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Literal, Optional

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

from gate import ledger
from gate.client_policy import placeholders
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
    # Sealed runs only: "baseline" runs the v1 agent (tag v1), "final" runs the v2 agent (tag v2).
    stage: Optional[Literal["baseline", "final"]] = None
    agent: ModelSpec
    user: ModelSpec
    max_concurrency: int = Field(default=1, ge=1, le=2)
    max_steps: int = 200
    max_errors: int = 10
    max_retries: int = Field(default=2, ge=0)
    retry_delay: float = 30.0
    policy_file: str = DEFAULT_POLICY

    @field_validator("task_ids", mode="before")
    @classmethod
    def _ids_as_str(cls, v: Any) -> Any:
        # Before validation, so YAML integers (task_ids: [0, 1]) become tau2's string IDs.
        # Only lists are converted: a bare string such as "31" must fail, not become ["3", "1"].
        return [str(x) for x in v] if isinstance(v, list) else v

    @field_validator("policy_file")
    @classmethod
    def _policy_inside_repo(cls, v: str) -> str:
        # The path is written to the committed resolved config, so it must be repo-relative.
        # data/ is skipped by the clean-tree check, so a policy there could change unnoticed.
        p = Path(v)
        if p.is_absolute() or ".." in p.parts:
            raise ValueError("policy_file must be a path inside the repo, relative to its root")
        if p.parts and p.parts[0] == "data":
            raise ValueError("policy_file must not be under data/")
        return v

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

    @model_validator(mode="after")
    def _stage_only_on_test(self) -> "RunSpec":
        # A train run with a stage would be read as a sealed run's record (check_sealed_stage).
        if self.stage is not None and self.split != "test":
            raise ValueError("stage is only for the sealed runs on the test split")
        return self

    def model_ids(self) -> list[str]:
        return [self.agent.model, self.user.model]


def load_spec(path: Path) -> RunSpec:
    spec = RunSpec.model_validate(yaml.safe_load(path.read_text()))
    if path.stem != spec.run_id:
        raise ValueError(f"run_id {spec.run_id!r} must match the file name {path.name!r}")
    return spec


# --------------------------------------------------------------------------- git


def _git(*args: str, cwd: Optional[Path] = None) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd or REPO_ROOT, capture_output=True, text=True, check=False
    ).stdout.strip()


def _git_ok(*args: str) -> bool:
    return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, check=False).returncode == 0


def is_tracked(path: str) -> bool:
    """True if git tracks this repo-relative path. Paths under tau2/ are checked in the submodule."""
    parts = Path(path).parts
    cwd, rel = REPO_ROOT, path
    if len(parts) > 1 and parts[0] == TAU2_DIR.name:
        cwd, rel = TAU2_DIR, str(Path(*parts[1:]))
    return subprocess.run(
        ["git", "ls-files", "--error-unmatch", "--", rel],
        cwd=cwd, capture_output=True, check=False,
    ).returncode == 0


def matches_head(path: str, local_bytes: Optional[bytes] = None) -> bool:
    """True if the file's bytes equal its committed version at HEAD (paths under tau2/: the submodule's HEAD).

    Pass `local_bytes` when the caller already read the file, so the bytes checked are the bytes used.
    """
    parts = Path(path).parts
    cwd, rel = REPO_ROOT, path
    if len(parts) > 1 and parts[0] == TAU2_DIR.name:
        cwd, rel = TAU2_DIR, str(Path(*parts[1:]))
    if local_bytes is None:
        local = REPO_ROOT / path
        if not local.is_file():
            return False
        local_bytes = local.read_bytes()
    committed = subprocess.run(["git", "show", f"HEAD:{rel}"], cwd=cwd, capture_output=True, check=False)
    return committed.returncode == 0 and committed.stdout == local_bytes


# Untracked files here change what a run does, so they count as uncommitted changes.
RUN_CODE_DIRS = ("src", "configs", "client")


def untracked_run_files(allowed: tuple[str, ...] = ()) -> list[str]:
    """Untracked, not ignored files under RUN_CODE_DIRS, except the `allowed` repo-relative paths."""
    out = _git("status", "--porcelain", "--untracked-files=all", "--", *RUN_CODE_DIRS)
    files = [line[3:] for line in out.splitlines() if line.startswith("?? ")]
    # Resolved configs are records the runner writes once a run starts, not inputs to a run.
    return [f for f in files if f not in allowed
            and not (f.startswith("configs/") and f.endswith(".resolved.yaml"))]


def git_state(policy_file: Optional[str] = None, allowed: tuple[str, ...] = (),
              policy_bytes: Optional[bytes] = None, config_file: Optional[str] = None) -> dict[str, Any]:
    """Commit, tau2 commit and whether the run would use anything no commit holds.

    Dirty means any of these:
    - modified tracked files outside data/
    - untracked files under src/, configs/ or client/, except `allowed` (such as this run's
      own resolved config)
    - a policy file whose bytes differ from HEAD
    - a run config that is not a file committed at HEAD
    """
    dirty = _git("status", "--porcelain", "--untracked-files=no", "--", ".", ":(exclude)data")
    untracked = untracked_run_files(allowed)
    policy_uncommitted = policy_file is not None and not matches_head(policy_file, policy_bytes)
    config_uncommitted = config_file is not None and not matches_head(config_file)
    return {
        "git_commit": _git("rev-parse", "HEAD") or "none",
        "git_dirty": bool(dirty) or bool(untracked) or policy_uncommitted or config_uncommitted,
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
        raise SystemExit("Refusing a test-split run: commit your changes first (untracked files under "
                         "src/, configs/ or client/ count).")
    if not confirm_test:
        raise SystemExit("Test-split runs need --confirm-test. Read SPEC.md section 2, rule 4.")


# A sealed run is done when every conversation finished ("complete"), or when the conversations that
# never finished were closed as failures ("closed", PREREG.md section 4).
DONE_STATUSES = ("complete", "closed")


def check_sealed_rerun(run_id: str, results_path: Path, resolved_path: Path,
                       ledger_path: Optional[Path] = None, backup_root: Optional[Path] = None) -> None:
    """A sealed run is run once. Resuming is allowed only from its own results.json.

    Without results.json, tau2 would quietly rerun every conversation and overwrite the scores
    and fingerprints. A done or void sealed run is never run again. A run counts as started once
    a conversation of it started (STARTED_MARK), a ledger row shows calls or conversations, or the
    backup holds its results. On Ctrl+C tau2 exits without the ledger row, but the mark is already
    written. A crash or Ctrl+C before the first conversation leaves nothing to protect, so the
    run may start again (resolved_path, its record, is kept and checked as for a resume).
    """
    import csv

    rows: list[dict] = []
    path = ledger_path or LEDGER_PATH
    if path.exists():
        with path.open() as f:
            rows = [r for r in csv.DictReader(f) if r["run_id"] == run_id]
    done = [r["status"] for r in rows if r["status"] in DONE_STATUSES]
    if done:
        raise SystemExit(f"Refusing: sealed run {run_id} is already {done[0]} and is never run again.")
    void = [r["status"] for r in rows if is_void(r["status"])]
    if void:
        raise SystemExit(f"Refusing: sealed run {run_id} is void ({void[0]}). A void sealed run is never "
                         "resumed or rerun (PREREG.md section 3).")
    backup = backup_root / run_id if backup_root is not None else None
    ran = ((results_path.parent / STARTED_MARK).exists()
           or (backup is not None and ((backup / STARTED_MARK).exists() or (backup / results_path.name).exists()))
           or any(int(r.get("agent_calls") or 0) or int(r.get("conversations_done") or 0)
                  or int(r.get("infra_errors") or 0) for r in rows))
    if ran and not results_path.exists():
        raise SystemExit(f"Refusing: sealed run {run_id} was started but {results_path.name} is missing. "
                         "Restore the run folder from the backup copy. Rerunning would repeat sealed "
                         "conversations.")


SEALED_MANIFEST = REPO_ROOT / "configs" / "sealed.yaml"
# Paths whose content decides what a run does. A sealed run must use exactly their version at its tag:
# the runner's own modules, the folder for agent fixes (src/gate/agent/, PREREG.md section 2), the
# client policy, the model list, the sealed list, the dependencies and the tau2 commit. Analysis code
# (checker, judge, metrics) is not here: a run never loads it, and check_loaded_modules refuses a
# sealed run that loads any gate module outside these paths.
RUN_FILES = ("src/gate/__init__.py", "src/gate/runner.py", "src/gate/ledger.py", "src/gate/llm_patch.py",
             "src/gate/policy_patch.py", "src/gate/models.py", "src/gate/client_policy.py", "src/gate/agent",
             "client/policy.md", "configs/free_models.yaml", "configs/sealed.yaml", "pyproject.toml", "uv.lock",
             "tau2")
STAGE_TAGS = {"baseline": "v1", "final": "v2"}
# Settings that must be the same in both sealed runs. configs/sealed.yaml pins them at the prereg tag.
# The retry and concurrency settings decide which conversations end as infrastructure errors.
PINNED_SETTINGS = ("seed", "max_steps", "max_errors", "max_retries", "retry_delay", "max_concurrency")
# A sealed run may close conversations that never finished only after it started on this many days.
CLOSE_AFTER_DAYS = 3
# A sealed run whose status carries one of these is void: it is never resumed or rerun (PREREG.md
# section 3). Its conversations did not all use the client policy, or the run loaded unfrozen code.
VOID_MARKS = ("policy_mismatch", "unfrozen_code")
# Files that must exist at the `v2` tag before the final run (PREREG.md sections 4 and 7).
REQUIRED_AT_V2 = ("src/gate/metrics.py", "src/gate/said_vs_did.py", "docs/simulator_tagging.md",
                  "data/labels/labels.jsonl", "data/labels/kappa.json")
# What those files must hold at `v2` (DEVIATIONS.md, 2026-12-04): the 50 practice labels, every one
# with all three answers, and kappa computed with the checker exactly as frozen at `v2`.
LABELED_RUNS = ("persona-vague", "persona-pushy", "fix-check")  # DEVIATIONS.md, 2026-12-02
PRACTICE_LABELS = 50
LABEL_QUESTIONS = ("task_resolved", "false_success_claim", "policy_violation")
CHECKER_FILE = "src/gate/said_vs_did.py"
# A row of the deviations table that can disclose a changed run file: dated, and approved by Aakash with
# a date (DEVIATIONS.md, 2026-12-04). It must name the file in backticks.
APPROVED_ROW = re.compile(r"^\|\s*\d{4}-\d{2}-\d{2}\s*\|.*\|\s*Aakash, \d{4}-\d{2}-\d{2}\s*\|\s*$")
# Where fixes live. A hash of its files (the agent's code and instructions) is recorded with every run
# and on every attempt, so a run that mixes two agents shows (DEVIATIONS.md, 2026-12-04).
AGENT_DIR = REPO_ROOT / "src" / "gate" / "agent"
# Written into the run folder, and its backup copy, when the first conversation of a run starts.
STARTED_MARK = "conversations_started.txt"
# Held while a runner works on a run folder, so a second runner cannot run the same conversations.
LOCK_FILE = ".runner.lock"


def is_void(status: str) -> bool:
    return any(mark in status for mark in VOID_MARKS)


def load_sealed_manifest(path: Optional[Path] = None) -> Optional[dict[str, Any]]:
    """configs/sealed.yaml: the sealed tasks and the policy they run with, fixed at the prereg tag."""
    p = path or SEALED_MANIFEST
    if not p.exists():
        return None
    data = yaml.safe_load(p.read_text()) or {}
    data["tasks"] = [str(t) for t in data.get("tasks") or []]
    return data


def is_sealed_run(spec: RunSpec, task_ids: list[str], manifest: Optional[dict[str, Any]]) -> bool:
    """A run is sealed if it uses tau2's test split or any task in configs/sealed.yaml."""
    return spec.split == "test" or bool(manifest and set(task_ids) & set(manifest["tasks"]))


def check_manifest_since_prereg() -> None:
    """configs/sealed.yaml must be exactly as committed with the prereg tag."""
    if not _git_ok("cat-file", "-e", "prereg:configs/sealed.yaml"):
        raise SystemExit("Refusing a sealed run: configs/sealed.yaml is not in the `prereg` tag.")
    if _git("diff", "--name-only", "prereg", "HEAD", "--", "configs/sealed.yaml"):
        raise SystemExit("Refusing a sealed run: configs/sealed.yaml changed after the `prereg` tag.")


def check_sealed_setup(spec: RunSpec, task_ids: list[str], policy_sha: str,
                       manifest: Optional[dict[str, Any]], tasks_sha: Optional[str] = None,
                       tau2_commit: Optional[str] = None) -> None:
    """A sealed run uses exactly the sealed tasks, policy, models, settings and trials pinned in sealed.yaml.

    tasks_sha is tasks_digest() of the tasks tau2 loaded, so other task files under the same IDs fail.
    tau2_commit is the tau2 checkout's commit: tau2 holds the scoring, so both sealed runs use one.
    """
    if manifest is None:
        raise SystemExit("Refusing a sealed run: configs/sealed.yaml is missing. It is committed with the prereg tag.")
    if not matches_head("configs/sealed.yaml"):
        raise SystemExit("Refusing a sealed run: configs/sealed.yaml differs from the last commit.")
    outside = sorted(set(task_ids) - set(manifest["tasks"]), key=int)
    if outside:
        raise SystemExit(f"Refusing a sealed run: it mixes in tasks that are not sealed: {', '.join(outside)}")
    missing = sorted(set(manifest["tasks"]) - set(task_ids), key=int)
    if missing:
        raise SystemExit(f"Refusing a sealed run: it must run every sealed task. Missing: {', '.join(missing)}")
    if tasks_sha is None or tasks_sha != manifest.get("tasks_sha256"):
        raise SystemExit("Refusing a sealed run: the tasks tau2 loaded are not the ones pinned in "
                         "configs/sealed.yaml (tasks_sha256).")
    if tau2_commit is None or tau2_commit != manifest.get("tau2_commit"):
        raise SystemExit("Refusing a sealed run: tau2 is not at the commit pinned in configs/sealed.yaml.")
    if spec.policy_file != manifest.get("policy_file") or policy_sha != manifest.get("policy_sha256"):
        raise SystemExit("Refusing a sealed run: its policy is not the one pinned in configs/sealed.yaml.")
    if spec.stage is None:
        raise SystemExit("Refusing a sealed run: set stage: baseline or stage: final in its config.")
    if spec.trials != (manifest.get("trials") or {}).get(spec.stage):
        raise SystemExit(f"Refusing a sealed run: the {spec.stage} run has {spec.trials} trial(s), but "
                         "configs/sealed.yaml pins a different number.")
    differ = [k for k in PINNED_SETTINGS if getattr(spec, k) != manifest.get(k)]
    differ += [role for role in ("agent", "user")
               if getattr(spec, role).model_dump() != {"args": {}, **(manifest.get(role) or {})}]
    if differ:
        raise SystemExit(f"Refusing a sealed run: {', '.join(differ)} differ from configs/sealed.yaml.")


def check_sealed_stage(spec: RunSpec, ledger_path: Optional[Path] = None,
                       manifest: Optional[dict[str, Any]] = None) -> None:
    """The baseline runs the agent as tagged v1, the final run the agent as tagged v2, each once."""
    import csv

    tag = STAGE_TAGS[spec.stage]
    if not _git("tag", "--list", tag):
        raise SystemExit(f"Refusing the sealed {spec.stage} run: the `{tag}` tag does not exist yet.")
    changed = _git("diff", "--name-only", tag, "HEAD", "--", *RUN_FILES)
    if changed:
        raise SystemExit(f"Refusing the sealed {spec.stage} run: files that decide what a run does changed "
                         f"since `{tag}`: {', '.join(changed.split())}")
    records = [yaml.safe_load(p.read_text()) or {} for p in sorted((REPO_ROOT / "configs").glob("*.resolved.yaml"))]
    others = [r.get("run_id") for r in records if r.get("stage") == spec.stage and r.get("run_id") != spec.run_id]
    if others:
        raise SystemExit(f"Refusing: a sealed {spec.stage} run already exists ({', '.join(others)}). "
                         "Each sealed task runs once in the baseline and once in the final run.")
    if spec.stage == "final":
        missing = [p for p in REQUIRED_AT_V2 if not _git_ok("cat-file", "-e", f"v2:{p}")]
        if missing:
            raise SystemExit(f"Refusing the final run: these must exist at the `v2` tag: {', '.join(missing)} "
                             "(PREREG.md sections 4 and 7).")
        # Fixes live in src/gate/agent/. Any other file that decides what a run does must stay as at
        # v1, or be named in DEVIATIONS.md, so the baseline and the final run differ only in the agent.
        if not _git("tag", "--list", "v1"):
            raise SystemExit("Refusing the final run: the `v1` tag does not exist.")
        other = [p for p in RUN_FILES if p != "src/gate/agent"]
        changed = _git("diff", "--name-only", "v1", "v2", "--", *other).split()
        rows = new_approved_deviations()
        undisclosed = [p for p in changed if not any(f"`{p}`" in row for row in rows)]
        if undisclosed:
            raise SystemExit("Refusing the final run: these changed between `v1` and `v2` and are not named, in "
                             "backticks, in a dated DEVIATIONS.md row approved by Aakash and added between `v1` "
                             f"and `v2`: {', '.join(undisclosed)}. Only src/gate/agent/ may change freely.")
        check_labels_and_kappa_at_v2()
        manifest = manifest or load_sealed_manifest() or {}
        sealed_tasks = sorted(manifest.get("tasks") or [], key=int)
        baselines = {r.get("run_id") for r in records
                     if r.get("stage") == "baseline" and r.get("split") == "test"
                     and sorted((str(x) for x in r.get("task_ids") or []), key=int) == sealed_tasks
                     and r.get("trials") == (manifest.get("trials") or {}).get("baseline")}
        path = ledger_path or LEDGER_PATH
        done: set[str] = set()
        if path.exists():
            with path.open() as f:
                # A void baseline also counts as run: it is reported as void (PREREG.md section 3).
                done = {r["run_id"] for r in csv.DictReader(f)
                        if r["status"] in DONE_STATUSES or is_void(r["status"])}
        if not baselines & done:
            raise SystemExit("Refusing the final run: no finished sealed baseline run exists.")


def deviation_rows(text: str) -> list[str]:
    """The rows of the first table in DEVIATIONS.md, the deviations. The flagged tau2 issues come after it."""
    lines = text.splitlines()
    start = next((i for i, line in enumerate(lines) if line.startswith("| Date | What changed |")), None)
    if start is None:
        return []
    rows = []
    for line in lines[start + 2:]:  # skip the header and its |---| line
        if not line.startswith("|"):
            break
        rows.append(line)
    return rows


def new_approved_deviations() -> list[str]:
    """Rows added to the deviations table between `v1` and `v2`, dated and approved by Aakash.

    Refuses if any line of DEVIATIONS.md at `v1` was changed or removed since: an edited old row would
    otherwise read as a new one.
    """
    diff = _git("diff", "--no-color", "--no-ext-diff", "--unified=0", "v1", "HEAD", "--", "DEVIATIONS.md")
    removed = [line for line in diff.splitlines() if line.startswith("-") and not line.startswith("---")]
    if removed:
        raise SystemExit(f"Refusing the final run: {len(removed)} line(s) of DEVIATIONS.md as at `v1` were changed "
                         "or removed. Rows are only ever added (PREREG.md section 3).")
    old = set(deviation_rows(_git("show", "v1:DEVIATIONS.md")))
    return [row for row in deviation_rows(_git("show", "v2:DEVIATIONS.md"))
            if row not in old and APPROVED_ROW.match(row)]


def check_labels_and_kappa_at_v2() -> None:
    """At `v2`: the 50 practice labels, each with all three answers, and kappa computed with the checker
    exactly as frozen at `v2` (PREREG.md section 7; DEVIATIONS.md, 2026-12-04)."""
    latest: dict[tuple[str, str, int], dict[str, Any]] = {}
    for line in _git("show", "v2:data/labels/labels.jsonl").splitlines():
        if line.strip():
            r = json.loads(line)
            latest[(str(r.get("run_id")), str(r.get("task_id")), int(r.get("trial") or 0))] = r
    complete = [k for k, r in latest.items()
                if k[0] in LABELED_RUNS and all(r.get(q) in ("yes", "no") for q in LABEL_QUESTIONS)]
    if len(complete) != PRACTICE_LABELS:
        raise SystemExit(f"Refusing the final run: `v2` holds {len(complete)} complete practice labels, not "
                         f"{PRACTICE_LABELS} (PREREG.md section 7).")
    checker = subprocess.run(["git", "show", f"v2:{CHECKER_FILE}"], cwd=REPO_ROOT, capture_output=True, check=False)
    try:
        kappa = json.loads(_git("show", "v2:data/labels/kappa.json") or "{}")
    except json.JSONDecodeError:
        kappa = {}
    if checker.returncode != 0 or kappa.get("checker_sha256") != hashlib.sha256(checker.stdout).hexdigest():
        raise SystemExit("Refusing the final run: data/labels/kappa.json at `v2` does not name the SHA-256 of "
                         f"{CHECKER_FILE} at `v2` (checker_sha256), so kappa was not computed with the frozen checker.")


def agent_sha256() -> str:
    """SHA-256 of the files in src/gate/agent/: the agent's code and its instructions. Python's caches and
    hidden files (such as a .DS_Store that macOS writes) are left out."""
    h = hashlib.sha256()
    for path in sorted(AGENT_DIR.rglob("*")):
        rel = path.relative_to(AGENT_DIR)
        if (path.is_file() and "__pycache__" not in rel.parts and path.suffix != ".pyc"
                and not any(part.startswith(".") for part in rel.parts)):
            h.update(str(path.relative_to(AGENT_DIR)).encode() + b"\0" + path.read_bytes() + b"\0")
    return h.hexdigest()


def error_kind(exc: BaseException) -> str:
    """The kind of error that ended an attempt, for attempts.jsonl and the rerun check.

    Model-call errors carry the kind gate.llm_patch gave them (too_large, fatal, busy, rate_limited, a stop
    kind, or network). 'other' is an error raised outside a model call, in tau2's or the agent's own code.
    'stop' is any other stop of the whole run, and 'interrupt' is Ctrl+C or the process being stopped.
    """
    from tau2.utils.errors import NonRetryableError

    seen: set[int] = set()
    e: Optional[BaseException] = exc
    while e is not None and id(e) not in seen:
        seen.add(id(e))
        kind = getattr(e, "gate_kind", None)
        if kind:
            return str(kind)
        e = e.__cause__ or e.__context__
    if isinstance(exc, NonRetryableError):
        return "stop"
    return "other" if isinstance(exc, Exception) else "interrupt"


def quiet_tau2_progress() -> None:
    """Every run shows counts only (DEVIATIONS.md, 2026-12-04).

    tau2's status line prints a running average reward next to the task that is running, which
    together reveal each task's result. Its per-conversation panels are switched off separately
    (run_tasks(console_display=False)). Sealed runs must not show scores (PREREG.md section 3), and
    labeled practice runs must not show them before Aakash has labeled every conversation.
    """
    from tau2.runner import progress

    def counts_only(self) -> None:
        while not self._stop_event.wait(timeout=30.0):
            with self._lock:
                if not self.running_tasks:
                    continue
                text = f"Status: {self.completed_count}/{self.total_count} complete (no scores shown)."
            progress.ConsoleDisplay.console.print(progress.Text(text=text, style="cyan"))

    progress.StatusMonitor._monitor = counts_only


def install_attempt_log(run_dir: Path, backup_dir: Optional[Path] = None, agent_digest: str = "") -> None:
    """Log every attempt of a conversation in attempts.jsonl: a "start" line, and a "fail" line if it raises.

    tau2 retries a conversation inside a run (max_retries) and saves only its last failure. On
    Ctrl+C tau2 ends the process at once (os._exit), and a kill or a power loss saves nothing, so
    such an attempt shows as a start with no end. A fail line from a quota stop or an interrupt
    has stop=true: it is not a failure of the conversation, and the 3-day close does not count it
    (PREREG.md section 4). Every line carries this invocation's id, because attempt numbers start
    again at 1 on each resume. The first attempt also writes STARTED_MARK into the run folder and
    its backup copy, so check_sealed_rerun knows that conversations ran, even after a Ctrl+C.
    A start line carries the agent's hash (agent_sha256), and a fail line the error's kind (error_kind).
    """
    import threading
    import uuid

    from tau2.runner import batch
    from tau2.utils.errors import NonRetryableError

    original = getattr(batch.run_with_retry, "__wrapped__", batch.run_with_retry)
    lock = threading.Lock()
    invocation = f"{ledger.utc_now()}-{uuid.uuid4().hex[:8]}"
    mark_dirs = [run_dir] + ([backup_dir] if backup_dir is not None else [])

    def log(entry: dict[str, Any]) -> None:
        with lock:
            for d in mark_dirs:
                mark = d / STARTED_MARK
                if not mark.exists():
                    try:
                        d.mkdir(parents=True, exist_ok=True)
                        mark.write_text(ledger.utc_now() + "\n")
                    except OSError:
                        pass  # tried again at the next attempt
            ledger.append_attempt(run_dir, entry)

    def run_with_retry(run_fn, *args, **kwargs):
        task = kwargs["task"] if "task" in kwargs else (args[0] if args else None)
        trial = kwargs["trial"] if "trial" in kwargs else (args[1] if len(args) > 1 else None)
        attempt = 0

        def logged():
            nonlocal attempt
            attempt += 1
            who = {"invocation": invocation, "task_id": str(getattr(task, "id", "")), "trial": trial,
                   "attempt": attempt}
            log({"event": "start", "utc": ledger.utc_now(), **who, "agent_sha256": agent_digest[:12]})
            try:
                return run_fn()
            except BaseException as e:  # noqa: BLE001 - logged, then raised unchanged
                stop = isinstance(e, NonRetryableError) or not isinstance(e, Exception)
                log({"event": "fail", "utc": ledger.utc_now(), **who, "stop": stop, "kind": error_kind(e),
                     "error_type": type(e).__name__, "error": ledger.scrub(str(e))[:300]})
                raise

        return original(logged, *args, **kwargs)

    run_with_retry.__wrapped__ = original
    batch.run_with_retry = run_with_retry


@contextlib.contextmanager
def run_lock(run_dir: Path, run_id: str):
    """One runner per run folder. A second one would run the same pending conversations again.

    The operating system frees the lock when the process ends in any way, os._exit and SIGKILL included.
    """
    import fcntl

    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / LOCK_FILE, "a") as f:
        try:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"Refusing: another runner is already running {run_id}. Let it end, or stop it, "
                             "then start again.") from None
        yield


def check_sealed_config(config_path: Path, run_id: str) -> None:
    """A sealed run's config must be configs/<run_id>.yaml, committed with the prereg tag and unchanged since."""
    rel = f"configs/{run_id}.yaml"
    if config_path.resolve() != (REPO_ROOT / rel).resolve():
        raise SystemExit(f"Refusing a sealed run: its config must be {rel}.")
    if not matches_head(rel):
        raise SystemExit(f"Refusing a sealed run: {rel} differs from the last commit.")
    if not _git_ok("cat-file", "-e", f"prereg:{rel}"):
        raise SystemExit(f"Refusing a sealed run: {rel} is not in the `prereg` tag.")
    if _git("diff", "--name-only", "prereg", "HEAD", "--", rel):
        raise SystemExit(f"Refusing a sealed run: {rel} changed after the `prereg` tag.")


def unfrozen_gate_modules(modules: Any) -> list[str]:
    """Repo-relative files of loaded gate modules that lie outside RUN_FILES."""
    root = REPO_ROOT.resolve()
    gate_dir = root / "src" / "gate"
    frozen = [(root / p).resolve() for p in RUN_FILES if p.startswith("src/")]
    out = []
    for module in modules:
        f = getattr(module, "__file__", None)
        if not f:
            continue
        path = Path(f).resolve()
        if path.is_relative_to(gate_dir) and not any(path == q or path.is_relative_to(q) for q in frozen):
            out.append(str(path.relative_to(root)))
    return sorted(out)


def check_loaded_modules() -> None:
    """Refuse a sealed run that loads gate code the stage tag does not freeze."""
    outside = unfrozen_gate_modules(list(sys.modules.values()))
    if outside:
        raise SystemExit(f"Refusing a sealed run: it loads gate code that is not frozen at the stage tag: "
                         f"{', '.join(outside)}. Agent fixes belong in src/gate/agent/.")


def check_resume_code(resolved_path: Path) -> None:
    """A sealed run resumes only if the files that decide what it does are unchanged since it started. The final
    run also resumes only while `v2` points to the commit it pointed to at the first start (DEVIATIONS.md,
    2026-12-18).

    Other commits (labels, analysis, the memo) may come in between: a long run spans several days.
    """
    if not resolved_path.exists():
        return
    record = yaml.safe_load(resolved_path.read_text()) or {}
    start = record.get("git_commit")
    if not start or not _git_ok("cat-file", "-e", f"{start}^{{commit}}"):
        raise SystemExit("Refusing to resume: the commit this sealed run started on is not in the repo.")
    changed = _git("diff", "--name-only", start, "HEAD", "--", *RUN_FILES)
    if changed:
        raise SystemExit("Refusing to resume: files that decide what a run does changed since this sealed run "
                         f"started: {', '.join(changed.split())}")
    if record.get("stage") == "final" and (not record.get("v2_commit") or record.get("v2_commit") != v2_commit()):
        raise SystemExit("Refusing to resume: `v2` does not point to the commit it pointed to when this final run "
                         "first started (v2_commit in its record). The scores are refused if `v2` moved "
                         "(DEVIATIONS.md, 2026-12-18).")


def check_tau2_data_dir() -> None:
    """tau2 loads .env itself and then reads its tasks, database and policy from TAU2_DATA_DIR, if set."""
    from tau2.utils import utils as tau2_utils

    if Path(tau2_utils.DATA_DIR).resolve() != (TAU2_DIR / "data").resolve():
        raise SystemExit("Refusing to run: tau2 would read its data from another folder (TAU2_DATA_DIR is set, "
                         "maybe in .env). Remove it so tau2 uses the pinned tau2/data.")


def tasks_digest(tasks: list) -> str:
    """SHA-256 of the tasks exactly as tau2 loaded them, in task ID order."""
    payload = [t.model_dump(mode="json") for t in sorted(tasks, key=lambda t: int(t.id))]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def run_start_days(run_id: str, ledger_path: Optional[Path] = None) -> set[str]:
    """UTC days on which an invocation of this run started: each ledger row's end time minus its wall time.

    A row is written when an invocation ends. An invocation stopped with Ctrl+C writes none, so
    its day does not count, which can only delay a close.
    """
    import csv

    path = ledger_path or LEDGER_PATH
    days: set[str] = set()
    if path.exists():
        with path.open() as f:
            for r in csv.DictReader(f):
                if r["run_id"] != run_id:
                    continue
                end = dt.datetime.fromisoformat(r["timestamp_utc"])
                start = end - dt.timedelta(seconds=float(r.get("wall_seconds") or 0))
                days.add(start.astimezone(dt.timezone.utc).date().isoformat())
    return days


def failure_days(run_dir: Path) -> dict[tuple[str, str], set[str]]:
    """For each conversation (task_id, trial), the UTC days of its failed attempts in attempts.jsonl.

    Quota stops and interrupts (stop=true) are not failures of the conversation and do not count.
    """
    path = run_dir / ledger.ATTEMPTS
    days: dict[tuple[str, str], set[str]] = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            entry = json.loads(line)
            if entry.get("event") != "fail" or entry.get("stop"):
                continue
            key = (str(entry.get("task_id")), str(entry.get("trial")))
            days.setdefault(key, set()).add(str(entry.get("utc") or "")[:10])
    return days


def close_status(expected: int, results_path: Path, min_days: int = CLOSE_AFTER_DAYS) -> tuple[int, str]:
    """(conversations that never finished, why they may not be closed yet). Closing is allowed when why is "".

    Allowed when every conversation was tried, some still end in an infrastructure error, and each
    of those failed on at least `min_days` different days (UTC), as attempts.jsonl shows. The
    reasons give counts only: a sealed run never shows which task is stuck.
    """
    if not results_path.exists():
        return 0, "the run has no results yet."
    sims = json.loads(results_path.read_text()).get("simulations") or []
    if len(sims) < expected:
        return 0, f"only {len(sims)} of {expected} conversations were tried. Resume first."
    unfinished = [(str(s.get("task_id")), str(s.get("trial"))) for s in sims if ledger._termination(s) == ledger.INFRA]
    if not unfinished:
        return 0, "every conversation finished."
    days = failure_days(results_path.parent)
    short = sum(1 for key in unfinished if len(days.get(key, set())) < min_days)
    if short:
        return len(unfinished), (f"{short} of the {len(unfinished)} unfinished conversation(s) failed on fewer "
                                 f"than {min_days} different days (UTC). Resume on another day "
                                 "(PREREG.md section 4).")
    return len(unfinished), ""


def unfinished_to_close(expected: int, results_path: Path, min_days: int = CLOSE_AFTER_DAYS) -> int:
    """How many conversations a sealed run may close as failures. Refuses unless closing is allowed."""
    never, why = close_status(expected, results_path, min_days)
    if why:
        raise SystemExit(f"Refusing to close: {why}")
    return never


def check_not_closable(expected: int, results_path: Path) -> None:
    """Once a sealed run may be closed, it is not resumed: its unfinished conversations already count as failures."""
    never, why = close_status(expected, results_path)
    if not why:
        raise SystemExit(f"Refusing to resume: {never} conversation(s) never finished and each failed on "
                         f"{CLOSE_AFTER_DAYS} different days. They count as failures (PREREG.md section 4). "
                         "Close the run with --close-unfinished.")


# What a sealed run folder may publish. Everything else, including files a later tau2 or gate
# version might write there, stays out of git.
SEALED_PUBLIC = (".gitignore", "score.json", "tasks.sha256", "run_info.json.gz", "api_stats.jsonl")

SEAL_GITIGNORE = """\
# Sealed run (PREREG.md, blinding). Written by gate.runner. Only the files listed below are
# committed: the overall score, the fingerprints of the conversations and per-task scores, and the
# run info. Conversations and per-task scores stay out of git until the final run is done.
# Delete this file only after the final run is done.
*
""" + "".join(f"!{name}\n" for name in SEALED_PUBLIC)


def seal_run_dir(run_dir: Path) -> None:
    """Keep a sealed run's conversations out of git, whatever its run_id. Refuse if git disagrees."""
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / ".gitignore").write_text(SEAL_GITIGNORE)

    def ignored(name: str) -> bool:
        rel = (run_dir / name).relative_to(REPO_ROOT)
        return subprocess.run(["git", "check-ignore", "-q", str(rel)], cwd=REPO_ROOT, check=False).returncode == 0

    for secret in ("tasks/0.json.gz", "results.json", ".results_x.json", "work/x", "anything_new.json"):
        if not ignored(secret):
            raise SystemExit(f"Refusing a sealed run: git would not ignore {run_dir.name}/{secret}.")
    for public in SEALED_PUBLIC:
        if ignored(public):
            raise SystemExit(f"Refusing a sealed run: git would ignore {run_dir.name}/{public}.")


BACKUP_ENV = "SEALED_BACKUP_DIR"


def check_backup_dir(value: Optional[str]) -> Path:
    """The folder for the second copy of sealed runs: set in .env, existing, outside the repo.

    It lives in .env (gitignored) so the local path never reaches the public repo.
    """
    if not value:
        raise SystemExit(f"Refusing a sealed run: set {BACKUP_ENV} in .env to the folder for the second copy "
                         "of sealed conversations (PREREG.md, blinding).")
    path = Path(value).expanduser()
    if not path.is_dir():
        raise SystemExit(f"Refusing a sealed run: the {BACKUP_ENV} folder does not exist.")
    if repo_relative(path) is not None:
        raise SystemExit(f"Refusing a sealed run: the {BACKUP_ENV} folder must be outside the repo.")
    return path


def backup_sealed_run(run_dir: Path, backup_root: Path) -> int:
    """Copy a sealed run folder to backup_root/<run_id> and check the copy. Returns the task files checked.

    The raw results keep tau2's tracebacks, which can carry an API key (ledger.redact_keys). Only
    their redacted text reaches the backup, written first: the raw text never lands there, and the
    copy shows the run started even if the rest of the copy fails.
    """
    target = backup_root / run_dir.name
    target.mkdir(parents=True, exist_ok=True)
    for src in [run_dir / "results.json", *run_dir.glob(".results_*")]:
        if src.is_file():
            tmp = target / f".redacting-{src.name}"
            tmp.write_text(ledger.redact_keys(src.read_text(errors="replace")))
            os.replace(tmp, target / src.name)
    shutil.copytree(run_dir, target, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("results.json", ".results_*", LOCK_FILE))
    if not (target / ledger.FINGERPRINTS).exists():
        return 0
    bad = ledger.verify_fingerprints(target)
    if bad:
        raise RuntimeError(f"the backup copy does not match {ledger.FINGERPRINTS}: {', '.join(bad[:5])}")
    return sum(1 for _ in (target / "tasks").glob("*.json.gz"))


# --------------------------------------------------------------------------- tau2


def build_tau2_config(spec: RunSpec):
    from gate import agent as gate_agent
    from tau2.data_model.simulation import TextRunConfig

    # The agent comes from src/gate/agent/, where fixes live (PREREG.md section 2). At v1 it is
    # tau2's own llm_agent. A fix registers its agent with tau2 there, so this file does not change.
    gate_agent.install()
    # num_retries=0: LiteLLM's own sync retries do not wait. gate.llm_patch backs off instead.
    return TextRunConfig(
        domain="retail",
        task_split_name=spec.split,
        task_ids=spec.task_ids,
        num_tasks=spec.num_tasks,
        agent=gate_agent.AGENT,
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
        # tau2 logs "FINISHED SIMULATION ... Task: N, Reward: R" at INFO, which would show each
        # sealed task's result. ERROR is tau2's default; it is set here so it cannot change quietly.
        log_level="ERROR",
    )


def resolve_tasks(tau2_config) -> list:
    from tau2.runner.batch import _load_run_tasks  # pinned tau2; private but stable here

    return _load_run_tasks(tau2_config)


def preflight_policy(tau2_config, tasks: list, policy_text: str) -> None:
    """Before any API call, check that the agent of a real conversation reads policy_text.

    Builds one conversation the way tau2's runner does (the language binding, the environment,
    the agent and the user simulator) and the run's info record. Building makes no model call.
    Exits if any of them carries another policy.
    """
    from gate import policy_patch
    from tau2.runner.build import build_text_orchestrator
    from tau2.runner.helpers import get_info

    policy_patch.install(policy_text)
    orch = build_text_orchestrator(tau2_config, tasks[0])
    agent_policy = getattr(orch.agent, "domain_policy", "") or ""
    info_policy = get_info(tau2_config, tasks=tasks[:1]).environment_info.policy
    if not (orch.environment.get_policy() == policy_text and agent_policy.startswith(policy_text)
            and info_policy == policy_text):
        raise SystemExit("Policy check failed: tau2 would not give the agent the run's policy_file. Nothing was run.")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def v2_commit() -> str:
    """The commit the `v2` tag points to, or "" if there is no such tag."""
    return _git("rev-parse", "-q", "--verify", "refs/tags/v2^{commit}")


def resolved_record(spec: RunSpec, task_ids: list[str], state: dict[str, Any],
                    policy_sha256: Optional[str] = None, agent_digest: Optional[str] = None) -> dict[str, Any]:
    """The run's resolved config. policy_sha256 is the hash of the bytes the agent was given, and
    agent_digest the hash of the agent's files (agent_sha256). The final run's record also holds the commit
    `v2` points to (v2_commit). It is written once, at the first start, and a resume and the scores refuse if
    `v2` moves (DEVIATIONS.md, 2026-12-18). It changes no conversation."""
    policy_sha256 = policy_sha256 or sha256(REPO_ROOT / spec.policy_file)
    agent_digest = agent_digest or agent_sha256()
    record = {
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
        "policy_sha256": policy_sha256,
        "evaluation": "tau2 env evaluation type (database end state only)",
        "communicate_scorer": "substring (no LLM)",
        "patches": "gate.llm_patch: backoff, quota stop, network stop, 600 s request limit, error kinds, "
                   "cached-token usage; gate.policy_patch: the agent reads policy_file",
        "stage": spec.stage,
        "agent_sha256": agent_digest,
    }
    if spec.stage == "final":
        record["v2_commit"] = v2_commit()
    return record


# A resume must keep all of these. agent_sha256 refuses a resume with another agent, so a run never
# mixes two (DEVIATIONS.md, 2026-12-04).
SAME_RUN_KEYS = ("tau2_commit", "split", "task_ids", "trials", "seed", "agent", "user",
                 "max_steps", "max_errors", "policy_sha256", "stage", "agent_sha256")


def repo_relative(path: Path) -> Optional[str]:
    """The repo-relative form of a path, or None if it lies outside the repo."""
    try:
        return str(path.resolve().relative_to(REPO_ROOT.resolve()))
    except ValueError:
        return None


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
            # A run with no calls for this role says nothing about its cost, so it is skipped.
            if (row["agent_model"] == spec.agent.model and row["user_model"] == spec.user.model
                    and int(row["conversations_done"] or 0) > 0 and int(row[f"{role}_calls"] or 0) > 0):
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
    # A measured run can show 0 calls per conversation (every conversation ended at once): no limit binds.
    per_day = [x for x in (rpd / calls_per_conv if rpd and calls_per_conv else None,
                           tpd / tokens_per_conv if tpd and tokens_per_conv else None,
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


def measured_minutes_per_conv(spec: RunSpec) -> Optional[tuple[str, float]]:
    """Wall-clock minutes per conversation, from data/ledger.csv only (DEVIATIONS.md, 2026-12-04).

    The free limits alone understate the time: the free endpoint's busy errors and retries dominate
    it (SPEC.md section 9). Takes the latest ledger row of the same agent and user models that
    finished conversations, and divides its wall time by the conversations that row finished (the
    rise in conversations_done since the run's previous row). It never opens a run folder. Until Dec
    2026 it read the latest run's conversations.csv, which since the baseline was a sealed run's
    per-conversation file.
    """
    import csv

    if not LEDGER_PATH.exists():
        return None
    latest = None
    done_before: dict[str, int] = {}
    with LEDGER_PATH.open() as f:
        for row in csv.DictReader(f):
            done = int(row.get("conversations_done") or 0)
            new = done - done_before.get(row["run_id"], 0)
            done_before[row["run_id"]] = max(done, done_before.get(row["run_id"], 0))
            wall = float(row.get("wall_seconds") or 0)
            if (row["agent_model"] == spec.agent.model and row["user_model"] == spec.user.model
                    and new > 0 and wall > 0):
                latest = (row["run_id"], wall / new / 60)
    return latest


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
    print(f"  policy: {spec.policy_file} (sha256 {sha256(REPO_ROOT / spec.policy_file)[:12]})")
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
        if fit["minutes_per_conv"] is not None and fit["conv_per_day"] is not None:
            print(f"    free limits allow ~{fit['minutes_per_conv']:.1f} min per conversation, "
                  f"~{fit['conv_per_day']:.0f} conversations a day, ~{fit['days']:.1f} day(s) for this run")
        for w in fit["warnings"]:
            print(f"    WARNING: {w}")
        if fit["missing"]:
            print(f"    limits not filled in configs/free_models.yaml: {', '.join(fit['missing'])}")
    pace = measured_minutes_per_conv(spec)
    if pace:
        run_id, minutes = pace
        print(f"  measured pace in run {run_id}: ~{minutes:.0f} min per conversation (wall clock), so "
              f"~{todo * minutes / 60:.1f} hours of running for this run, one conversation at a time")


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


def backup_or_exit(run_dir: Path, backup_root: Path) -> None:
    """Copy a sealed run folder before a start or resume. Refuse to start if the copy fails."""
    try:
        checked = backup_sealed_run(run_dir, backup_root)
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f"Refusing to start: the backup copy failed ({type(e).__name__}). "
                         "Fix the backup folder first.") from e
    print(f"Backup: copied the run folder before starting ({checked} task files checked).")


def record_run_end(spec: RunSpec, args: argparse.Namespace, state: dict[str, Any], task_ids: list[str],
                   run_dir: Path, results_path: Path, policy_text: str, status: str, note: str,
                   stats: dict[str, Any], wall: float, backup_root: Optional[Path], sealed: bool) -> str:
    """Write the run outputs, the score of a finished sealed baseline, the backup and the ledger row.

    A sealed run shows and publishes an overall score only once it is done, and only for the
    baseline: a score at every quota stop would reveal single tasks, and the final run's score is
    first computed after the tagging (PREREG.md sections 3 and 4). Returns the final status.
    """
    from gate import llm_patch, policy_patch

    if results_path.exists():
        ledger.append_infra_log(results_path, run_dir)
    rows = ledger.write_run_outputs(spec.run_id, results_path, run_dir) if results_path.exists() else []
    tot = ledger.totals(rows)
    expected = len(task_ids) * spec.trials
    if status == "complete" and (tot.get("conversations_done", 0) < expected or tot.get("infra_errors")):
        status = "incomplete"
    if results_path.exists():
        sims = json.loads(results_path.read_text()).get("simulations") or []
        finished = [s for s in sims if ledger._termination(s) != ledger.INFRA]
        wrong = policy_patch.mismatched_conversations(finished, policy_text)
        if wrong:
            # Keep incomplete, a quota stop, a crash or an interrupt visible: the mismatch is added.
            status = "policy_mismatch" if status in DONE_STATUSES else f"{status}+policy_mismatch"
            note = (f"{len(wrong)} conversation(s) did not use {spec.policy_file}: "
                    f"{', '.join(wrong[:10])}. {note}").strip()
    if sealed:
        # Checked again at the end: a fix module imported lazily during the run is caught too.
        outside = unfrozen_gate_modules(list(sys.modules.values()))
        if outside:
            status = f"{status}+unfrozen_code"
            note = f"loaded gate code not frozen at the stage tag: {', '.join(outside)}. {note}".strip()
    publish_score = sealed and spec.stage == "baseline" and status in DONE_STATUSES
    if publish_score:
        ledger.write_score(spec.run_id, rows, run_dir, expected)
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "api_stats.jsonl").open("a") as f:  # one line per invocation, by error kind
        f.write(json.dumps({"timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                            "status": status, "stats": stats}) + "\n")
    if backup_root is not None and results_path.exists():
        try:
            checked = backup_sealed_run(run_dir, backup_root)
            print(f"Backup: second copy written and checked ({checked} task files).")
        except Exception as e:  # noqa: BLE001 - never lose the ledger row over the backup
            print(f"WARNING: the backup copy failed ({type(e).__name__}). Copy the run folder by hand, "
                  "leaving out results.json and any .results_* file: they can hold an API key.")
            note = f"backup failed: {type(e).__name__}. {note}".strip()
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
    if publish_score:
        score = json.loads((run_dir / ledger.SCORE).read_text())
        print(f"Overall score: {score['successes']}/{score['conversations']} conversations succeeded.")
    elif sealed and spec.stage == "final" and status in DONE_STATUSES:
        print("Final run done. No score is shown: it is computed after the tagging (PREREG.md section 4).")
    kinds = {k.removeprefix("api_error_"): v for k, v in stats.items() if k.startswith("api_error_")}
    if kinds:
        print(f"API errors by kind: {kinds}. Retries: {stats.get('api_retries', 0)}.")
    if sealed and is_void(status):
        print("This sealed run is void (PREREG.md section 3). It is never resumed or rerun.")
    elif "policy_mismatch" in status:
        print("Do not resume a run that used the wrong policy. Fix the cause and start a new run_id.")
    elif status.split("+")[0] == "quota_stop" and llm_patch.STOP_REASON.get("kind") == "account":
        print("A Google account error stopped the run (DEVIATIONS.md, 2026-12-14). Fix the account: its key, "
              "project, model access or location. Then rerun the same command to resume.")
    elif status.split("+")[0] in ("quota_stop", "incomplete", "interrupted"):
        print("Rerun the same command to resume (after the quota resets, if it was a quota stop).")
    if note:
        print(f"Note: {note}")
    return status


# --------------------------------------------------------------------------- main


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("config", type=Path)
    p.add_argument("--dry-run", action="store_true", help="Print the plan. No API calls, no writes.")
    p.add_argument("--confirm-test", action="store_true", help="Required for test-split runs.")
    p.add_argument("--allow-dirty", action="store_true",
                   help="Train split only: allow uncommitted changes (recorded in the ledger).")
    p.add_argument("--close-unfinished", action="store_true",
                   help=f"Sealed runs only: once every conversation that never finished has failed on "
                        f"{CLOSE_AFTER_DAYS} different days (UTC), close them as failures (PREREG.md section 4). "
                        "No API calls.")
    p.add_argument("--check-only", action="store_true",
                   help="Run every check a real start runs, including the sealed-run checks, then stop before "
                        "any conversation. No API calls, and no run record is written.")
    args = p.parse_args(argv)

    spec = load_spec(args.config)
    check_free(spec.model_ids())
    policy_path = REPO_ROOT / spec.policy_file
    if not policy_path.is_file():
        raise SystemExit(f"policy_file not found: {spec.policy_file}")
    if not policy_path.resolve().is_relative_to(REPO_ROOT.resolve()):
        raise SystemExit(f"policy_file must resolve inside the repo (is it a symlink?): {spec.policy_file}")
    policy_bytes = policy_path.read_bytes()
    policy_text = policy_bytes.decode("utf-8")
    policy_sha = hashlib.sha256(policy_bytes).hexdigest()
    resolved_path = REPO_ROOT / "configs" / f"{spec.run_id}.resolved.yaml"
    config_rel = repo_relative(args.config)
    # This run's own resolved config is written by the runner, so it does not make the tree dirty.
    state = git_state(spec.policy_file, allowed=(str(resolved_path.relative_to(REPO_ROOT)),),
                      policy_bytes=policy_bytes, config_file=config_rel)
    if config_rel is None:
        state["git_dirty"] = True  # a config outside the repo is in no commit
    if state["tau2_commit"] != TAU2_PINNED:
        raise SystemExit(f"tau2 is at {state['tau2_commit'][:7]}, expected pinned {TAU2_PINNED[:7]}")
    check_tau2_data_dir()

    tau2_config = build_tau2_config(spec)
    agent_digest = agent_sha256()  # the agent build_tau2_config just loaded
    tasks = resolve_tasks(tau2_config)
    task_ids = [str(t.id) for t in tasks]
    run_dir = RUNS_DIR / spec.run_id
    results_path = run_dir / "results.json"
    manifest = load_sealed_manifest()
    sealed = is_sealed_run(spec, task_ids, manifest)
    print_plan(spec, task_ids, done_conversations(results_path))
    if sealed:
        print("  SEALED run: only counts are shown. A finished baseline shows its overall score; the final run "
              "shows none (PREREG.md, blinding)")
    preflight_policy(tau2_config, tasks, policy_text)
    print(f"  policy check: the agent reads {spec.policy_file} (checked on task {task_ids[0]}, no API call)")
    unfilled = placeholders(policy_text)
    if unfilled:
        print(f"  WARNING: {spec.policy_file} still has placeholders: {', '.join(unfilled)}")
    if args.dry_run:
        return 0
    if unfilled:
        raise SystemExit(f"Refusing to run: {spec.policy_file} still has placeholders ({', '.join(unfilled)}).")

    if sealed:
        check_test_guard(args.confirm_test, state)
        check_sealed_config(args.config, spec.run_id)
        check_manifest_since_prereg()
        check_sealed_setup(spec, task_ids, policy_sha, manifest, tasks_digest(tasks), state["tau2_commit"])
        check_sealed_stage(spec, manifest=manifest)
        check_resume_code(resolved_path)
        seal_run_dir(run_dir)
    elif args.close_unfinished:
        raise SystemExit("--close-unfinished is for sealed runs only.")
    elif state["git_dirty"] and not args.allow_dirty:
        raise SystemExit("Uncommitted changes. Commit first, or pass --allow-dirty for a train run.")

    with run_lock(run_dir, spec.run_id):
        from dotenv import load_dotenv

        env_file = REPO_ROOT / ".env"
        if env_file.exists():
            # override=True: a key in .env wins over an old one exported in the shell.
            load_dotenv(env_file, override=True)
        else:
            print("No .env file found. Using API keys from the shell environment.")
        check_keys(spec)
        backup_root = check_backup_dir(os.environ.get(BACKUP_ENV)) if sealed else None
        if sealed:
            check_sealed_rerun(spec.run_id, results_path, resolved_path, backup_root=backup_root)
            if not args.close_unfinished:
                check_not_closable(len(task_ids) * spec.trials, results_path)

        from gate import llm_patch, policy_patch
        from tau2.evaluator.evaluator import EvaluationType
        from tau2.runner.batch import run_tasks
        from tau2.utils.errors import NonRetryableError

        if sealed:
            check_loaded_modules()
        record = resolved_record(spec, task_ids, state, policy_sha, agent_digest)
        if resolved_path.exists():
            check_resume_matches(resolved_path, record)
        if args.check_only:
            if backup_root is not None:  # the backup copy is the one start step left: check it can be written
                probe = backup_root / f".check-only-{os.getpid()}"
                probe.write_text("probe\n")
                probe.unlink()
            if args.close_unfinished:
                if not resolved_path.exists():
                    raise SystemExit("Refusing to close: this sealed run has not started.")
                unfinished_to_close(len(task_ids) * spec.trials, results_path)
            print("All checks passed. No conversation was run, and no run record was written.")
            return 0
        if args.close_unfinished:
            if not resolved_path.exists():
                raise SystemExit("Refusing to close: this sealed run has not started.")
            never = unfinished_to_close(len(task_ids) * spec.trials, results_path)
            note = f"{never} conversation(s) never finished and count as failures (PREREG.md section 4)."
            record_run_end(spec, args, state, task_ids, run_dir, results_path, policy_text, "closed", note,
                           {}, 0.0, backup_root, sealed)
            return 0
        run_dir.mkdir(parents=True, exist_ok=True)
        if results_path.exists():
            # A Ctrl+C skips the end of a run. Log its failed attempts before tau2 drops them, and refresh
            # the fingerprints, so the copy below is checked against the folder as it is now.
            ledger.append_infra_log(results_path, run_dir)
            ledger.write_run_outputs(spec.run_id, results_path, run_dir)
        if backup_root is not None:
            backup_or_exit(run_dir, backup_root)  # a Ctrl+C skips the copy at the end, so copy before each start
        if not resolved_path.exists():
            resolved_path.write_text(yaml.safe_dump(record, sort_keys=False))

        llm_patch.install()
        policy_patch.install(policy_text)
        install_attempt_log(run_dir, backup_root / spec.run_id if backup_root is not None else None,
                            agent_digest)
        quiet_tau2_progress()
        status, note = "complete", ""
        start = time.time()
        try:
            run_tasks(
                tau2_config,
                tasks,
                save_path=results_path,
                save_dir=run_dir / "work",
                evaluation_type=EvaluationType.ENV,
                console_display=False,  # per-conversation panels show each reward
            )
        except llm_patch.NetworkStop as e:
            status, note = "interrupted", ledger.scrub(str(e))[:300]
        except NonRetryableError as e:
            status, note = "quota_stop", ledger.scrub(str(e))[:300]
        except KeyboardInterrupt:
            status, note = "interrupted", "Ctrl+C"
        except Exception as e:  # noqa: BLE001
            status, note = "crashed", f"{type(e).__name__}: {ledger.scrub(str(e))[:250]}"
            raise
        finally:
            status = record_run_end(spec, args, state, task_ids, run_dir, results_path, policy_text, status, note,
                                    dict(llm_patch.STATS), round(time.time() - start, 1), backup_root, sealed)
        return 0 if status == "complete" else 1


if __name__ == "__main__":
    sys.exit(main())
