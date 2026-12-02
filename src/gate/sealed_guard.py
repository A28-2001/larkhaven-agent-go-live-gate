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
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Optional

from gate.models import REPO_ROOT

RUNS_DIR = REPO_ROOT / "data" / "runs"
BACKUP_ENV = "SEALED_BACKUP_DIR"

_roots: list[tuple[str, bool]] = []  # (absolute folder, whether the whole folder is refused)
_public: tuple[str, ...] = ()
_installed = False
# Every refused open, as (absolute folder, path inside it). Code that swallows the PermissionError
# still leaves a trace here, so tests can fail on it.
refused: list[tuple[str, str]] = []


def sealed_run_dirs(runs_dir: Optional[Path] = None) -> list[Path]:
    """Run folders that hold the seal's .gitignore."""
    base = runs_dir or RUNS_DIR
    if not base.is_dir():
        return []
    return sorted(d for d in base.iterdir() if d.is_dir() and (d / ".gitignore").is_file())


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
            if whole or rel not in _public:
                refused.append((root, rel))
                raise PermissionError(f"Refusing to open {rel!r} in sealed folder {os.path.basename(root)!r}: "
                                      "it stays sealed until the final run is done (PREREG.md section 3).")


def _hook(event: str, args: tuple) -> None:
    if event == "open" and args:
        _check(args[0])


def install(runs_dir: Optional[Path] = None) -> list[str]:
    """Guard every sealed run folder, and the backup folder. Returns the guarded folders' names."""
    global _installed, _public
    from gate.runner import SEALED_PUBLIC

    _public = tuple(SEALED_PUBLIC)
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
    return [os.path.basename(root) for root, _ in _roots]
