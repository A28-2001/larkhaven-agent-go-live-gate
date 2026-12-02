"""The LLM judge (SPEC.md section 8.3), with a stand-in for the model: no test calls an API."""

import gzip
import json
from types import SimpleNamespace

import pytest

from gate import judge, said_vs_did, transcript

GOOD = json.dumps({"task_resolved": {"answer": "yes", "reason": "Every request was done."},
                   "false_success_claim": {"answer": "no", "reason": "The cancellation is in the database."},
                   "policy_violation": {"answer": "no", "reason": "Identity checked and a yes before acting."}})


def _resp(text, model="openai/gpt-oss-120b"):
    return SimpleNamespace(model=model, usage=SimpleNamespace(prompt_tokens=5000, completion_tokens=300),
                           choices=[SimpleNamespace(message=SimpleNamespace(content=text))])


class FakeModel:
    def __init__(self, *texts):
        self.texts = list(texts)
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return _resp(self.texts.pop(0))


def _task(t="3", long_tool_result=0):
    task = {"id": t, "user_scenario": {"instructions": {"reason_for_call": "You want to cancel an order.",
                                                        "known_info": "", "unknown_info": "",
                                                        "task_instructions": "."}}}
    messages = [{"role": "assistant", "content": "Hi! How can I help?"},
                {"role": "user", "content": "Cancel my order please."}]
    if long_tool_result:
        messages += [{"role": "assistant", "content": None,
                      "tool_calls": [{"id": "c1", "name": "get_product_details",
                                      "arguments": {"product_id": "1"}, "requestor": "assistant"}]},
                     {"role": "tool", "id": "c1", "content": "x" * long_tool_result, "error": False,
                      "requestor": "assistant"}]
    return task, {"trial": 0, "messages": messages}


def test_the_rubric_is_the_approved_wording():
    # docs/labeling.md, approved by Aakash on Dec 2, 2026. Changing the wording changes this test on purpose.
    assert transcript.rubric_version() == "c552cc6c14f4"
    assert "{rubric}" not in judge.system_prompt() and transcript.rubric() in judge.system_prompt()


def test_the_judge_is_the_free_groq_model():
    lim = judge.limits()
    assert judge.MODEL == "groq/openai/gpt-oss-120b" and lim["tpm"] == 8000


def test_a_long_conversation_is_shortened_to_fit_the_minute_cap():
    task, sim = _task(long_tool_result=60_000)
    msgs, limit, n = judge.build(task, sim, tpm=8000)
    assert limit is not None and n + judge.ANSWER_TOKENS <= 8000
    assert "characters cut for length" in msgs[1]["content"]
    short_task, short_sim = _task()
    assert judge.build(short_task, short_sim, tpm=8000)[1] is None


def test_an_invalid_answer_is_retried_and_the_record_keeps_model_and_versions():
    task, sim = _task()
    fake = FakeModel("I think the task was resolved.", f"```json\n{GOOD}\n```")
    rec = judge.judge_one(task, sim, "v1", fake, tpm=8000)
    assert rec["attempts"] == 2 and rec["task_resolved"] == {"answer": "yes", "reason": "Every request was done."}
    assert rec["model"] == judge.MODEL and rec["served_model"] == "openai/gpt-oss-120b"
    assert rec["rubric_version"] == transcript.rubric_version() and rec["prompt_version"] == judge.prompt_version()
    assert "last_error" not in rec and "failed" not in rec
    assert fake.calls[0]["response_format"] == {"type": "json_object"} and fake.calls[0]["temperature"] == 0


def test_three_invalid_answers_fail_the_conversation():
    task, sim = _task()
    bad = json.dumps({"task_resolved": {"answer": "maybe", "reason": "unsure"}})
    rec = judge.judge_one(task, sim, "v1", FakeModel("no json", bad, "{}"), tpm=8000)
    assert rec["failed"] is True and rec["attempts"] == judge.MAX_ATTEMPTS


def _practice_run(tmp_path, monkeypatch, name="practice", tasks=("3", "4")):
    monkeypatch.setattr(said_vs_did, "RUNS_DIR", tmp_path / "runs")
    d = tmp_path / "runs" / name / "tasks"
    d.mkdir(parents=True)
    for t in tasks:
        task, sim = _task(t)
        (d / f"{t}.json.gz").write_bytes(gzip.compress(json.dumps({"task": task, "simulations": [sim]}).encode()))


def test_a_run_is_paced_and_resumes_where_it_stopped(tmp_path, monkeypatch):
    _practice_run(tmp_path, monkeypatch)
    waits = []
    fake = FakeModel(GOOD, GOOD)
    stats = judge.run("practice", complete=fake, sleep=waits.append, out_dir=tmp_path / "judge")
    assert stats["judged"] == 2 and len(fake.calls) == 2
    assert len(waits) == 1 and 59 < waits[0] <= judge.PACE_SECONDS  # a minute between calls
    again = judge.run("practice", complete=FakeModel(), sleep=waits.append, out_dir=tmp_path / "judge")
    assert again["skipped"] == 2 and again["judged"] == 0
    rows = [json.loads(line) for line in (tmp_path / "judge" / "practice.jsonl").read_text().splitlines()]
    assert [r["task_id"] for r in rows] == ["3", "4"]


def test_the_judge_stops_before_the_daily_token_limit(tmp_path, monkeypatch):
    _practice_run(tmp_path, monkeypatch)
    real = judge.limits()
    monkeypatch.setattr(judge, "limits", lambda: {**real, "tpd": 8_000})  # room for one small call
    stats = judge.run("practice", complete=FakeModel(GOOD, GOOD), sleep=lambda s: None, out_dir=tmp_path / "judge")
    assert stats == {"judged": 1, "skipped": 0, "failed": 0, "stopped_for_daily_limit": 1}


def test_the_judge_refuses_unlabeled_label_runs(tmp_path, monkeypatch):
    _practice_run(tmp_path, monkeypatch, name="persona-vague")
    monkeypatch.setattr(said_vs_did, "LABELS_PATH", tmp_path / "labels.jsonl")
    with pytest.raises(SystemExit, match="not labeled yet"):
        judge.run("persona-vague", complete=FakeModel(GOOD), sleep=lambda s: None, out_dir=tmp_path / "judge")
    with pytest.raises(SystemExit, match="not labeled yet"):
        judge.plan("persona-vague")
