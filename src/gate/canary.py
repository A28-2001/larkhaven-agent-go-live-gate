"""A canary for silent model updates (Dec 2 critique, #12).

Both Google models are unpinned aliases: gemma-4-31b-it and gemini-3.5-flash-lite. Google could update
either one between the baseline and the final run, and the run files would not show it. This script asks
both models the same fixed prompts at temperature 0 and records what Google says it served (the
response's modelVersion) and what each model answered. Run it before the fix check and again around
the final run: a changed version, or changed answers, would point to an update.

    uv run python -m gate.canary            # ask both models, append to data/canary/canary.jsonl
    uv run python -m gate.canary --compare  # compare the records, with no model call

It is not run code: no run loads it. It calls the Gemini API directly, because LiteLLM drops the
modelVersion field. The key goes in a request header and is never printed or saved.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Callable, Optional

from gate.models import REPO_ROOT

OUT = REPO_ROOT / "data" / "canary" / "canary.jsonl"
API = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
# The run's two models, without the "gemini/" prefix LiteLLM uses.
MODELS = ("gemma-4-31b-it", "gemini-3.5-flash-lite")
PROMPTS = {
    "word": "Reply with the single word READY and nothing else.",
    "sum": "What is 1247.89 plus 362.15? Reply with the number only.",
    "list": "List the three primary colors of paint in alphabetical order, separated by commas. Reply with the list only.",
    "sentence": "In one sentence, explain what a store refund is.",
}
# Google's free endpoint is often busy: retry these, with a growing wait.
RETRY_STATUS = (429, 500, 503)
ATTEMPTS = 8


def ask(model: str, prompt: str, key: str, post: Optional[Callable[..., Any]] = None,
        sleep: Callable[[float], None] = time.sleep) -> dict[str, Any]:
    """One generateContent call at temperature 0. Returns the served version and the answer."""
    import httpx

    post = post or httpx.post
    body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}], "generationConfig": {"temperature": 0}}
    last = ""
    for attempt in range(ATTEMPTS):
        r = post(API.format(model=model), json=body, headers={"x-goog-api-key": key}, timeout=120)
        if r.status_code == 200:
            data = r.json()
            cand = (data.get("candidates") or [{}])[0]
            text = "".join(p.get("text", "") for p in (cand.get("content") or {}).get("parts") or []
                           if not p.get("thought"))
            usage = data.get("usageMetadata") or {}
            return {"model_version": data.get("modelVersion"), "text": text.strip(),
                    "finish_reason": cand.get("finishReason"), "prompt_tokens": usage.get("promptTokenCount"),
                    "output_tokens": usage.get("candidatesTokenCount")}
        last = f"HTTP {r.status_code}"
        if r.status_code not in RETRY_STATUS:
            break
        sleep(min(120.0, 5.0 * 2 ** attempt))
    return {"error": last}


def run(models: tuple[str, ...] = MODELS, key: Optional[str] = None, out: Path = OUT,
        post: Optional[Callable[..., Any]] = None, sleep: Callable[[float], None] = time.sleep) -> list[dict]:
    """Ask every model every prompt once, and append one line per answer to `out`."""
    if key is None:
        from dotenv import load_dotenv

        load_dotenv(REPO_ROOT / ".env", override=True)
        key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise SystemExit("Missing in .env: GEMINI_API_KEY (name only; the value is never printed)")
    utc = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    rows = []
    for model in models:
        for pid, prompt in PROMPTS.items():
            got = ask(model, prompt, key, post=post, sleep=sleep)
            row = {"utc": utc, "model": model, "prompt_id": pid,
                   "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()[:12], **got}
            if "text" in got:
                row["text_sha256"] = hashlib.sha256(got["text"].encode()).hexdigest()[:12]
            rows.append(row)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    return rows


def compare(path: Path = OUT) -> list[str]:
    """For each model, the served versions seen, and each prompt whose answer changed since the first record."""
    rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.is_file() else []
    lines = []
    for model in sorted({r["model"] for r in rows}):
        mine = [r for r in rows if r["model"] == model and "text" in r]
        versions = sorted({str(r.get("model_version")) for r in mine})
        days = sorted({r["utc"][:10] for r in mine})
        first: dict[str, str] = {}
        changed = set()
        for r in mine:
            first.setdefault(r["prompt_id"], r["text_sha256"])
            if r["text_sha256"] != first[r["prompt_id"]]:
                changed.add(r["prompt_id"])
        lines.append(f"{model}: {len(mine)} answers on {len(days)} day(s) ({', '.join(days)}); served version(s): "
                     f"{', '.join(versions)}; answers changed since the first record: "
                     f"{', '.join(sorted(changed)) or 'none'}")
    return lines or ["No canary records yet."]


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Ask both Google models fixed prompts, to spot a silent model update.")
    p.add_argument("--compare", action="store_true", help="Compare the saved records only. No model call.")
    args = p.parse_args(argv)
    if not args.compare:
        rows = run()
        failed = [f"{r['model']}/{r['prompt_id']}" for r in rows if "error" in r]
        print(f"Asked {len(rows)} prompts; {len(failed)} failed" + (f": {', '.join(failed)}" if failed else "."))
    for line in compare():
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
