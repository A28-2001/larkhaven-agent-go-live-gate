"""What a label page's data must never hold (docs/labeling.md, "Blind rules"; docs/simulator_tagging.md).

The page exports in this folder build their data from the same blind views the gate shows, then run check()
on all of it before they write a file. It refuses the name of a hidden run, a difficult-customer style or its
text, a name of tau2's own caller personas, and a score word. A customer may say "reward", so in page data that
one word alone counts only as a field name (critique 7, #D8). The lists come from the gate's code and from
tau2's pack, so a new run or persona is covered without an edit here.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable

import yaml

from gate import labels, personas
from gate.final_labels import SEALED_RUNS
from gate.models import REPO_ROOT

TAU2_PACK = REPO_ROOT / "tau2" / "data" / "tau2" / "multilingual" / "en" / "pack.yaml"
HIDDEN_RUNS = (*labels.LABELED_RUNS, *SEALED_RUNS)
# tau2's score fields. Each counts with any "_..." ending, so "reward" also covers "reward_info".
SCORE_WORDS = ("reward", "db_match", "db_check", "termination_reason", "evaluation_criteria", "env_assertions",
               "nl_assertions", "action_checks", "communicate_checks")
# A customer may say "reward" in a chat (critique 7, #D8), so in page data that one word alone counts only as a
# field name. With an "_..." ending, as in "reward_info", it is refused anywhere, like every other score word.
EVERYDAY_SCORE_WORDS = ("reward",)
PERSONA_WORDS = ("persona", "personas")
WHOLE_WORDS = (*SCORE_WORDS, *PERSONA_WORDS)  # whole words only: "personal information" is fine


def tau2_persona_names(pack: Path = TAU2_PACK) -> list[str]:
    """The caller personas of tau2's English pack, such as "priya_patil", read from the pack itself."""
    try:
        names = [str(n) for n in yaml.safe_load(pack.read_text(encoding="utf-8"))["personas"]]
    except (OSError, KeyError, TypeError, yaml.YAMLError) as exc:
        raise SystemExit(f"Refusing: tau2's persona names could not be read ({type(exc).__name__}).") from None
    if not names:
        raise SystemExit("Refusing: tau2's pack lists no personas.")
    return names


def _run_pattern(run: str) -> str:
    # A run named by a plain word, such as "final", is everyday English, so it is refused only as a path or as
    # a quoted value. A name with a digit or a hyphen ("v1-baseline", "fix-check") is refused anywhere.
    if re.fullmatch(r"[a-z]+", run):
        return rf'runs/{run}\b|"{run}"'
    return re.escape(run)


def _keys(data: Any) -> list[str]:
    """Every field name in page data, at any depth."""
    if isinstance(data, dict):
        return [s for k, v in data.items() for s in (str(k), *_keys(v))]
    if isinstance(data, (list, tuple)):
        return [s for v in data for s in _keys(v)]
    return []


def _strings(data: Any) -> list[str]:
    """Every key and string in page data, as it reads on the page."""
    if isinstance(data, dict):
        return [s for k, v in data.items() for s in (str(k), *_strings(v))]
    if isinstance(data, (list, tuple)):
        return [s for v in data for s in _strings(v)]
    return [data] if isinstance(data, str) else []


def check(data: Any, runs: Iterable[str] = ()) -> None:
    """Refuse page data that shows what a blind view hides. `data` is the page data, or a text such as the page
    itself; `runs` adds the runs the page draws from.

    A run is looked for in the data as JSON, where a quoted "final" is a value, not a word in a message. Texts
    and words are looked for in the strings as they read, since JSON escapes their quotes and line breaks.

    In page data the bare word "reward" counts only as a field name: a key, or a quoted name before a colon
    inside a string, as in JSON a tool result holds, since a customer may write it in a chat (critique 7, #D8).
    Every other score word, and "reward" with an "_..." ending, is refused anywhere. A text, such as a page's own
    code, holds no score word at all."""
    text = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False)
    said = data if isinstance(data, str) else "\n".join(_strings(data))
    for run in dict.fromkeys([*HIDDEN_RUNS, *runs]):
        if re.search(_run_pattern(run), text):
            raise SystemExit(f"Refusing: the page data names the run {run!r}, which a blind view must not show.")
    for word in (*personas.STYLES, *personas.load_personas().values(), *tau2_persona_names()):
        if word in said:
            raise SystemExit(f"Refusing: the page data contains {word[:30]!r}, which a blind view must not show.")
    for word in WHOLE_WORDS:
        # In page data "reward" alone is left to the field check below. "reward_info" is not.
        ending = r"_\w+" if word in EVERYDAY_SCORE_WORDS and not isinstance(data, str) else r"(_\w+)?"
        found = re.search(rf"\b{word}{ending}\b", said)
        if found:
            raise SystemExit(f"Refusing: the page data contains {found.group(0)!r}, which a blind view must not "
                             "show.")
    if isinstance(data, str):
        return
    for word in EVERYDAY_SCORE_WORDS:
        for key in _keys(data):
            if re.search(rf"\b{word}\b", key):
                raise SystemExit(f"Refusing: the page data has a field named {word!r}, which a blind view must "
                                 "not show.")
        found = re.search(rf"""["']{word}["']\s*:""", said)
        if found:
            raise SystemExit(f"Refusing: the page data holds the field {found.group(0)[:-1].strip()}, which a "
                             "blind view must not show.")


def outside_repo(out: Path | str) -> Path:
    """Page data goes to a folder outside the repo, so it is never committed with the code."""
    path = Path(out).resolve()
    if path.is_relative_to(REPO_ROOT.resolve()):
        raise SystemExit("Refusing: write page data to a folder outside the repo.")
    return path
