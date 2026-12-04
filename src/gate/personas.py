"""Difficult-customer runs: two persona styles on the same 10 practice tasks (SPEC.md section 8.5).

    uv run python -m gate.personas configs/persona-vague.yaml --dry-run   # plan only, no API calls
    uv run python -m gate.personas configs/persona-vague.yaml             # run (resumable)

How it works: tau2's task data has a `persona` field for the simulated customer
(`UserScenario.persona`), empty in all 114 retail tasks. tau2 puts it above the task's instructions
in the customer's prompt. This module sets it on every task of the run and changes nothing else, so
each task's goal, facts and expected outcome stay as they are. The texts are in client/personas.md,
picked by Aakash on Dec 2, 2026.

This module is not a run file (gate.runner.RUN_FILES). It runs gate.runner unchanged, after
swapping five of its functions for this process only:
- load_spec: a persona config nests the run settings under `run:`, so the plain runner refuses it;
- resolve_tasks: sets the persona on copies of the tasks tau2 loaded;
- preflight_policy: also checks, with no model call, that every customer prompt carries the persona;
- resolved_record: records the style and the sha256 of its text in the resolved config;
- measured_minutes_per_conv: the plan's pace comes from the public ledger only. The runner's own
  version reads the latest same-model run's conversations.csv, which on Dec 2, 2026 was the sealed
  baseline's (PREREG.md section 3 keeps that file sealed).
A sealed run never loads this module (gate.runner.check_loaded_modules refuses unfrozen gate code),
and a persona config must be a train run on the persona tasks with v1's settings.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import random
import re
import sys
import textwrap
from pathlib import Path
from typing import Any, Iterator, Optional

import yaml

from gate.models import REPO_ROOT

PERSONAS_FILE = REPO_ROOT / "client" / "personas.md"
V1_CONFIG = REPO_ROOT / "configs" / "v1.yaml"
STYLES = ("vague_impatient", "pushes_forbidden")
# The task draw, rule picked by Aakash on Dec 2, 2026: seed 300 (the runs' seed), 10 of the 30 v1
# tasks, the same 10 for both styles, so the styles compare with each other and with v1 task by task.
DRAW_SEED = 300
DRAW_SIZE = 10
# A persona run differs from v1 only in its persona, its tasks, its run_id and its purpose.
SAME_AS_V1 = ("split", "trials", "seed", "stage", "agent", "user", "max_concurrency", "max_steps",
              "max_errors", "max_retries", "retry_delay", "policy_file")
SWAPPED = ("load_spec", "resolve_tasks", "preflight_policy", "resolved_record", "measured_minutes_per_conv")

_BLOCK = re.compile(r"^<!-- persona:([a-z_]+) -->\n(.*?)\n<!-- /persona -->$", re.MULTILINE | re.DOTALL)


def load_personas(path: Path = PERSONAS_FILE) -> dict[str, str]:
    """Style -> persona text, exactly as written between the markers in client/personas.md."""
    found: dict[str, str] = {}
    for m in _BLOCK.finditer(path.read_text(encoding="utf-8")):
        style, text = m.group(1), m.group(2).strip()
        if style in found:
            raise ValueError(f"{path.name}: persona {style!r} is written twice")
        if not text or "\n" in text:
            raise ValueError(f"{path.name}: persona {style!r} must be one paragraph on one line")
        found[style] = text
    if set(found) != set(STYLES):
        raise ValueError(f"{path.name}: expected the personas {', '.join(STYLES)}, "
                         f"found {', '.join(sorted(found)) or 'none'}")
    return found


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def pick_tasks(seed: int = DRAW_SEED, size: int = DRAW_SIZE) -> list[str]:
    """The persona tasks, in numeric order: a seeded draw from the 30 v1 tasks."""
    from gate.coverage import pick_v1

    v1 = sorted(pick_v1(), key=int)
    return sorted(random.Random(seed).sample(v1, size), key=int)


def load_config(path: Path) -> tuple[str, Any]:
    """The persona style and the run settings of a persona config, checked against v1 and the draw."""
    from gate.runner import RunSpec

    data = yaml.safe_load(Path(path).read_text()) or {}
    if not isinstance(data, dict) or set(data) != {"persona", "run"}:
        raise SystemExit(f"{Path(path).name}: a persona config has exactly two keys, `persona` and `run`.")
    style = data["persona"]
    if style not in STYLES:
        raise SystemExit(f"{Path(path).name}: unknown persona {style!r}. Known: {', '.join(STYLES)}.")
    spec = RunSpec.model_validate(data["run"])
    if Path(path).stem != spec.run_id:
        raise SystemExit(f"{Path(path).name}: run_id {spec.run_id!r} must match the file name.")
    v1 = RunSpec.model_validate(yaml.safe_load(V1_CONFIG.read_text()))
    differ = [k for k in SAME_AS_V1 if getattr(spec, k) != getattr(v1, k)]
    if differ:
        raise SystemExit(f"{Path(path).name}: {', '.join(differ)} differ from configs/v1.yaml. A persona run "
                         "changes only the persona and the tasks.")
    drawn = pick_tasks()
    if spec.task_ids is None or sorted(spec.task_ids, key=int) != drawn:
        raise SystemExit(f"{Path(path).name}: task_ids must be the persona draw: {', '.join(drawn)}.")
    return style, spec


def check_customer_prompts(tau2_config: Any, tasks: list, text: str) -> None:
    """Exit unless every task's simulated customer would get the persona. Builds each conversation
    the way tau2's runner does, which makes no model call."""
    from tau2.runner.build import build_text_orchestrator

    want = textwrap.indent(text, "\t")  # how tau2 writes the persona into the customer's prompt
    for task in tasks:
        orch = build_text_orchestrator(tau2_config, task)
        if want not in orch.user.system_prompt:
            raise SystemExit(f"Persona check failed on task {task.id}: the simulated customer's prompt does not "
                             "carry the persona. Nothing was run.")


def public_pace(spec: Any, ledger_path: Optional[Path] = None) -> Optional[tuple[str, float]]:
    """Wall-clock minutes per conversation, from data/ledger.csv only (committed and public).

    Takes the latest ledger row of the same agent and user models that finished conversations, and
    divides its wall time by the conversations that row finished (the rise in conversations_done
    since the run's previous row). Never opens a run folder, so a sealed run's per-conversation file
    is never read.
    """
    import csv

    from gate import runner

    path = ledger_path or runner.LEDGER_PATH
    if not path.exists():
        return None
    latest = None
    done_before: dict[str, int] = {}
    with path.open() as f:
        for row in csv.DictReader(f):
            done = int(row.get("conversations_done") or 0)
            new = done - done_before.get(row["run_id"], 0)
            done_before[row["run_id"]] = max(done, done_before.get(row["run_id"], 0))
            wall = float(row.get("wall_seconds") or 0)
            if (row["agent_model"] == spec.agent.model and row["user_model"] == spec.user.model
                    and new > 0 and wall > 0):
                latest = (row["run_id"], wall / new / 60)
    return latest


def tasks_without(results_path: Path, text: str) -> list[str]:
    """Task ids saved in results.json whose task does not carry this persona text."""
    if not results_path.exists():
        return []
    data = json.loads(results_path.read_text())
    bad = {str(t.get("id")) for t in data.get("tasks") or []
           if ((t.get("user_scenario") or {}).get("persona")) != text}
    return sorted(bad, key=lambda i: (not i.isdigit(), int(i) if i.isdigit() else 0, i))


@contextlib.contextmanager
def patched_runner(config_path: Path, style: str, text: str, spec: Any) -> Iterator[None]:
    """Swap gate.runner's functions in SWAPPED for persona versions, and put them back afterwards."""
    from gate import runner

    saved = {name: getattr(runner, name) for name in SWAPPED}
    digest = text_sha256(text)

    def load_spec(path: Path) -> Any:
        if Path(path).resolve() != Path(config_path).resolve():
            raise SystemExit("gate.personas runs only the persona config it was given.")
        return spec

    def resolve_tasks(tau2_config: Any) -> list:
        out = []
        for task in saved["resolve_tasks"](tau2_config):
            if task.user_scenario.persona is not None:
                raise SystemExit(f"Task {task.id} already has a persona in tau2's data. Nothing was run.")
            copy = task.model_copy(deep=True)  # never change the tasks tau2 holds in memory
            copy.user_scenario.persona = text
            out.append(copy)
        return out

    def preflight_policy(tau2_config: Any, tasks: list, policy_text: str) -> None:
        saved["preflight_policy"](tau2_config, tasks, policy_text)
        check_customer_prompts(tau2_config, tasks, text)
        print(f"  persona check: every simulated customer's prompt carries the {style} persona "
              f"({len(tasks)} tasks, no API call)")

    def resolved_record(spec_: Any, task_ids: list[str], state: dict[str, Any],
                        policy_sha256: Optional[str] = None, agent_digest: Optional[str] = None) -> dict[str, Any]:
        record = saved["resolved_record"](spec_, task_ids, state, policy_sha256, agent_digest)
        record["persona"] = {"style": style, "file": "client/personas.md", "sha256": digest}
        return record

    swaps = {"load_spec": load_spec, "resolve_tasks": resolve_tasks,
             "preflight_policy": preflight_policy, "resolved_record": resolved_record,
             "measured_minutes_per_conv": public_pace}
    for name, fn in swaps.items():
        setattr(runner, name, fn)
    try:
        yield
    finally:
        for name, fn in saved.items():
            setattr(runner, name, fn)


def main(argv: Optional[list[str]] = None) -> int:
    from gate import runner

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("config", type=Path)
    p.add_argument("--dry-run", action="store_true", help="Print the plan. No API calls, no writes.")
    p.add_argument("--allow-dirty", action="store_true",
                   help="Allow uncommitted changes (recorded in the ledger), as for any train run.")
    p.add_argument("--check-only", action="store_true",
                   help="Run every check a real start runs, then stop before any conversation.")
    args = p.parse_args(argv)

    from gate import sealed_guard

    guarded = sealed_guard.install()
    print(f"Sealed guard on: no file of {len(guarded)} sealed folder(s) can be opened in this process.")
    style, spec = load_config(args.config)
    text = load_personas()[style]
    results_path = runner.RUNS_DIR / spec.run_id / "results.json"
    stale = tasks_without(results_path, text)
    if stale:
        raise SystemExit(f"Refusing: {results_path.parent.name} holds conversations whose task does not carry the "
                         f"{style} persona as written now (tasks {', '.join(stale)}). Use a new run_id.")
    print(f"Persona run {spec.run_id}: style {style}, text sha256 {text_sha256(text)[:12]}, "
          f"tasks {', '.join(spec.task_ids)}")
    forward = [str(args.config)] + [flag for flag, on in (("--dry-run", args.dry_run),
                                                         ("--allow-dirty", args.allow_dirty),
                                                         ("--check-only", args.check_only)) if on]
    with patched_runner(args.config, style, text, spec):
        code = runner.main(forward)
    if not (args.dry_run or args.check_only):
        stale = tasks_without(results_path, text)
        if stale:
            print(f"WARNING: saved tasks without the {style} persona: {', '.join(stale)}")
            return 1
    return code


if __name__ == "__main__":
    sys.exit(main())
