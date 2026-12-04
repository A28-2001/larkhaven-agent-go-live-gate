"""The model canary (src/gate/canary.py) with a fake Gemini API: no model call, no key."""

import json
from types import SimpleNamespace

from gate import canary


def _post(version="gemma-4-31b-it-001", busy=0):
    calls = []

    def post(url, json, headers, timeout):
        calls.append((url, headers))
        if len(calls) <= busy:
            return SimpleNamespace(status_code=503, json=lambda: {})
        text = "READY" if "READY" in json["contents"][0]["parts"][0]["text"] else "something"
        body = {"modelVersion": version, "candidates": [{"content": {"parts": [
            {"text": "thinking...", "thought": True}, {"text": text}]}, "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 9, "candidatesTokenCount": 1}}
        return SimpleNamespace(status_code=200, json=lambda: body)

    post.calls = calls
    return post


def test_the_canary_records_the_served_version_and_answers_without_the_key(tmp_path):
    out = tmp_path / "canary.jsonl"
    post = _post(busy=2)
    rows = canary.run(models=("gemma-4-31b-it",), key="FAKEKEY-canary", out=out, post=post, sleep=lambda s: None)
    assert len(rows) == len(canary.PROMPTS) and all(r["model_version"] == "gemma-4-31b-it-001" for r in rows)
    assert rows[0]["text"] == "READY"  # thought parts are left out
    assert all(h == {"x-goog-api-key": "FAKEKEY-canary"} for _, h in post.calls)  # a header, never the URL
    assert all("FAKEKEY" not in url for url, _ in post.calls)
    assert "FAKEKEY" not in out.read_text()


def test_compare_shows_a_changed_version_or_answer(tmp_path):
    out = tmp_path / "canary.jsonl"
    canary.run(models=("gemma-4-31b-it",), key="k", out=out, post=_post(), sleep=lambda s: None)
    assert "answers changed since the first record: none" in canary.compare(out)[0]
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    later = [r | {"utc": "2026-12-09T00:00:00+00:00", "model_version": "gemma-4-31b-it-002",
                  "text_sha256": "different" if r["prompt_id"] == "sum" else r["text_sha256"]} for r in rows]
    out.write_text(out.read_text() + "".join(json.dumps(r) + "\n" for r in later))
    line = canary.compare(out)[0]
    assert "gemma-4-31b-it-001, gemma-4-31b-it-002" in line and "first record: sum" in line
