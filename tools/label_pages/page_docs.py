"""Read the documents a label page saved, once its owner has pulled them out of the page's database.

A pull is a folder with one JSON file per document (p01.json, a01.json and so on), or one JSON file that
holds one document, a list of them, or an object of them keyed by document name. A document may come wrapped
as {"id": ..., "data": {...}}, as a database listing gives it. Every document needs "pos", its place on the page.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _unwrap(doc: Any) -> Any:
    if isinstance(doc, dict) and isinstance(doc.get("data"), dict) and "pos" not in doc:
        return doc["data"]
    return doc


def _listed(data: Any) -> Any:
    if isinstance(data, dict):
        return [data] if "pos" in _unwrap(data) else list(data.values())
    return data


def read_docs(src: Path | str, prefix: str, skip: tuple[str, ...] = ()) -> list[dict[str, Any]]:
    """The documents, in page order. `prefix` names the files of a folder ("p" for p01.json). A document whose
    "pos" is in `skip`, such as the practice page's "sample", is left out."""
    src = Path(src)
    try:
        if src.is_dir():
            named = [(f.stem, json.loads(f.read_text())) for f in sorted(src.glob(f"{prefix}*.json"))]
        else:
            items = _listed(json.loads(src.read_text()))
            named = [(None, d) for d in items] if isinstance(items, list) else None
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Could not read the pulled documents ({type(exc).__name__}).") from None
    if not named:
        raise SystemExit("No documents found: give a folder of documents or a JSON file that lists them.")
    docs, seen = [], set()
    for stem, raw in named:
        doc = _unwrap(raw)
        if isinstance(doc, dict) and doc.get("pos") in skip:
            continue
        try:
            pos = int(doc["pos"])
        except (TypeError, KeyError, ValueError):
            raise SystemExit('Every document needs "pos", its place on the page.') from None
        if stem is not None and stem != f"{prefix}{pos:02d}":
            raise SystemExit(f"File {stem}.json holds place {pos}.")
        if pos in seen:
            raise SystemExit(f"Place {pos} comes twice.")
        seen.add(pos)
        docs.append({**doc, "pos": pos})
    return sorted(docs, key=lambda d: d["pos"])
