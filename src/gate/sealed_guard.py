"""Refuse to open a sealed run's private files in this process (PREREG.md section 3, blinding).

A sealed run's folder holds the .gitignore that gate.runner.seal_run_dir writes. Its conversations,
per-task scores and attempt log stay away from every person and every piece of code until the final
run is done. Only the files the seal publishes (gate.runner.SEALED_PUBLIC) may be opened. The backup
copy named by SEALED_BACKUP_DIR (in .env) is refused whole, and so is a console log kept next to a
sealed run folder (data/runs/<run>-console.log).

install() adds a Python audit hook, which cannot be removed: from then on, any open() of such a file
in this process raises PermissionError. Analysis code (the persona runs, the checker, the metrics,
the judge, the labels) calls it first, and tests/conftest.py calls it for every test.

The sealed folders are found when install() runs. A folder sealed later in the same process is not
covered: no analysis process starts a sealed run.

After the final run, the guard opens in two steps, the order DEVIATIONS.md (2026-12-04) sets, and it
works out its step when install() runs:
1. Once the final run is done, a sealed run's conversation files (tasks/<id>.json.gz) may be read, for
   Aakash's labels and tags and then the checker. Each of these files also holds its conversation's score
   (reward_info), so at this step the guard alone does not keep the scores closed: every reader must drop
   them, as the label views and the checker do (critique 3, #D6). The run's other files, such as
   conversations.csv, results.json and the attempt log, stay refused.
2. Once his first pass and second look are committed and pushed, every file of a sealed run may be read,
   so the scores can be opened (gate.metrics final). The backup folder and console logs stay refused.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import Any, Optional

from gate.models import REPO_ROOT

RUNS_DIR = REPO_ROOT / "data" / "runs"
BACKUP_ENV = "SEALED_BACKUP_DIR"
# The sealed runs, by name: the baseline and the final run, the two configs with a stage. A folder with one
# of these names is sealed even without its .gitignore marker, which `git clean -fd`, `git stash -u` or
# checking out an older commit can remove (critique 3, #CS2).
SEALED_RUNS = ("v1-baseline", "final")

_roots: list[tuple[str, bool]] = []  # (absolute folder, whether the whole folder is refused)
_public: tuple[str, ...] = ()
_installed = False
_stage = 0  # 0 sealed, 1 conversations readable, 2 every file readable (see the module docstring)
CONVERSATION_FILE = re.compile(r"tasks/\d+\.json\.gz")
# Every refused open, as (absolute folder, path inside it). Code that swallows the PermissionError
# still leaves a trace here, so tests can fail on it.
refused: list[tuple[str, str]] = []


def sealed_run_dirs(runs_dir: Optional[Path] = None) -> list[Path]:
    """Sealed run folders: every folder that holds the seal's .gitignore, and every folder named after a
    sealed run, with its marker or without it."""
    base = runs_dir or RUNS_DIR
    if not base.is_dir():
        return []
    return sorted(d for d in base.iterdir()
                  if d.is_dir() and ((d / ".gitignore").is_file() or d.name in SEALED_RUNS))


def backup_dir() -> Optional[str]:
    """The backup folder's path, from the environment or .env. Only that one value is read."""
    value = os.environ.get(BACKUP_ENV)
    env_file = REPO_ROOT / ".env"
    if not value and env_file.is_file():
        from dotenv import dotenv_values

        value = dotenv_values(env_file).get(BACKUP_ENV)
    return value or None


def _check(path: Any) -> None:
    if isinstance(path, int):
        return
    try:
        p = os.path.abspath(os.fsdecode(path))
    except (TypeError, ValueError):
        return
    for root, whole in _roots:
        if p == root or p.startswith(root + os.sep):
            rel = os.path.relpath(p, root)
            opened = _stage >= 2 or (_stage >= 1 and CONVERSATION_FILE.fullmatch(rel.replace(os.sep, "/")))
            if whole or (rel not in _public and not opened):
                refused.append((root, rel))
                raise PermissionError(f"Refusing to open {rel!r} in sealed folder {os.path.basename(root)!r}: "
                                      "it stays sealed until the final run is done (PREREG.md section 3).")


def _hook(event: str, args: tuple) -> None:
    if event == "open" and args:
        _check(args[0])


def stage() -> int:
    """How far the sealed runs are open: 0, 1 or 2 (see the module docstring)."""
    from gate import final_labels

    row = final_labels.final_done()
    if row is None or any(m in row["status"] for m in final_labels.VOID_MARKS):
        return 0
    try:
        final_labels.check_second_look_done()
    except SystemExit:
        return 1
    return 2


def install(runs_dir: Optional[Path] = None) -> list[str]:
    """Guard every sealed run folder, and the backup folder. Returns the guarded folders' names."""
    global _installed, _public, _stage
    from gate.runner import SEALED_PUBLIC

    _public = tuple(SEALED_PUBLIC)
    _stage = stage()
    dirs = sealed_run_dirs(runs_dir)
    found = [(os.path.abspath(d), False) for d in dirs]
    # A console log kept next to a sealed run folder (data/runs/<run>-console.log) may show what the run
    # printed, so it is refused whole, like the backup.
    found += [(os.path.abspath(d.parent / f"{d.name}-console.log"), True) for d in dirs]
    backup = backup_dir()
    if backup:
        found.append((os.path.abspath(os.path.expanduser(backup)), True))
    for item in found:
        if item not in _roots:
            _roots.append(item)
    if not _installed:
        sys.addaudithook(_hook)
        _installed = True
    # Guarded by name above. Until every file may be read, a lost marker also stops the process: git no
    # longer ignores the run's files, so one `git add` could publish them (critique 3, #CS2).
    lost = [d.name for d in dirs if d.name in SEALED_RUNS and not (d / ".gitignore").is_file()]
    if lost and _stage < 2:
        raise SystemExit(f"Refusing: the sealed run folder {', '.join(lost)} has lost its seal marker (.gitignore), "
                         "so git no longer ignores its files. Put the marker back before anything else runs: "
                         "`git checkout -- data/runs/<run>/.gitignore` if it was committed, or else the text of "
                         "gate.runner.SEAL_GITIGNORE.")
    return [os.path.basename(root) for root, _ in _roots]
