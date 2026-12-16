"""tau2's user-only reviewer (gate.review), with a stand-in for the model: no test calls an API."""

import json
import shutil
from types import SimpleNamespace

import pytest

from gate import judge, models, review, runner, said_vs_did

V1 = said_vs_did.RUNS_DIR / "v1"
TASKS = ("31", "50")  # the two smallest v1 conversations: 2,055 and 1,947 prompt tokens
GROQ = "groq/openai/gpt-oss-120b"

CLEAN = json.dumps({"errors": [], "summary": "The customer followed the instructions."})
MINOR = json.dumps({"errors": [{"turn_idx": 3, "error_tags": ["other"], "severity": "minor",
                                "reasoning": "A small slip that changed nothing.", "user_message": "ok",
                                "correct_behavior": "okay"}], "summary": "One minor slip."})
CRITICAL = json.dumps({"errors": [{"turn_idx": 5, "error_tags": ["hallucination"], "severity": "critical_hindered",
                                   "reasoning": "Gave a zip code the instructions do not hold.",
                                   "user_message": "My zip is 12345.", "correct_behavior": "Say it is not known."}],
                       "summary": "The customer made up a zip code."})
DAILY = "Rate limit reached for model `openai/gpt-oss-120b` in organization `org_01abc` on tokens per day (TPD)"
VERDICT_FIELDS = ("summary", "user_error", "critical_user_error", "has_errors", "errors")


def _resp(text, model="openai/gpt-oss-120b"):
    return SimpleNamespace(model=model, usage=SimpleNamespace(prompt_tokens=2500, completion_tokens=400),
                           choices=[SimpleNamespace(message=SimpleNamespace(content=text), finish_reason="stop")])


class FakeModel:
    """Answers in order. An exception in the list is raised instead, as a provider error would be."""

    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        out = self.outcomes.pop(0)  # an unexpected call fails the test here
        if isinstance(out, Exception):
            raise out
        return _resp(out)


class RateLimitError(Exception):  # named like litellm's: errors are matched by class name
    pass


def _fake_final_labels(monkeypatch, check):
    """Stand in for gate.final_labels.check_ready_for_review, which is written and tested separately."""
    from gate import final_labels

    monkeypatch.setattr(final_labels, "check_ready_for_review", check)


@pytest.fixture
def practice(tmp_path, monkeypatch):
    """A made-up practice run: copies of two v1 conversations and of v1's run info. Returns the output folder."""
    monkeypatch.setattr(said_vs_did, "RUNS_DIR", tmp_path / "runs")
    # The reviewer reads runs by exact name: this made-up run stands in for a practice run.
    monkeypatch.setattr(said_vs_did, "DEVELOPMENT_RUNS", (*said_vs_did.DEVELOPMENT_RUNS, "practice"))
    monkeypatch.setattr(judge, "OUT_DIR", tmp_path / "judge")  # the judge's calls share the daily limits
    monkeypatch.setattr(review, "tau2_commit", lambda: runner.TAU2_PINNED)  # no git call in tau2/

    def not_asked(run_id):
        raise AssertionError("a practice run needs no final-run labels")

    _fake_final_labels(monkeypatch, not_asked)
    run_dir = tmp_path / "runs" / "practice"
    (run_dir / "tasks").mkdir(parents=True)
    for t in TASKS:
        shutil.copy(V1 / "tasks" / f"{t}.json.gz", run_dir / "tasks" / f"{t}.json.gz")
    shutil.copy(V1 / "run_info.json.gz", run_dir / "run_info.json.gz")
    return tmp_path / "review"


def _rows(out_dir, run_id="practice"):
    return [json.loads(line) for line in (out_dir / f"{run_id}.jsonl").read_text().splitlines()]


def test_a_run_is_paced_keeps_each_review_and_skips_done_conversations(practice):
    waits = []
    fake = FakeModel(CLEAN, MINOR)
    stats = review.run("practice", complete=fake, sleep=waits.append, out_dir=practice)
    assert stats == {"reviewed": 2, "skipped": 0, "failed": 0, "tau2_rejected": 0, "too_large": 0,
                     "stopped_for_daily_limit": 0}
    assert len(fake.calls) == 2 and len(waits) == 1 and 59 < waits[0] <= review.PACE_SECONDS  # a minute apart
    first, second = _rows(practice)
    for row in (first, second):
        assert row["run_id"] == "practice" and row["trial"] == 0 and row["review_model"] == GROQ
        assert row["tau2_commit"] == runner.TAU2_PINNED and row["prompt_version"] == review.prompt_version()
        assert row["utc"] and row["raw_reply"] and row["attempts"] == 1 and "failed" not in row
    assert (first["task_id"], second["task_id"]) == TASKS
    assert first["summary"] == "The customer followed the instructions." and first["errors"] == []
    assert (first["user_error"], first["critical_user_error"], first["has_errors"]) == (False, False, False)
    assert (second["user_error"], second["critical_user_error"], second["has_errors"]) == (True, False, True)
    assert second["errors"][0]["severity"] == "minor" and second["errors"][0]["turn_idx"] == 3
    again = review.run("practice", complete=FakeModel(), sleep=waits.append, out_dir=practice)
    assert again["skipped"] == 2 and again["reviewed"] == 0 and len(_rows(practice)) == 2
    assert review.load("practice", out_dir=practice) == {("31", 0): {"hindered": False, "helped": False}, ("50", 0): {"hindered": False, "helped": False}}


def test_only_the_free_groq_model_is_called_with_its_settings_set_here(practice):
    from tau2.config import DEFAULT_LLM_EVAL_USER_SIMULATOR
    from tau2.evaluator import review_llm_judge_user_only as ruo
    from tau2.utils import llm_utils

    before = ruo.generate, llm_utils.completion
    refused = []

    class Snooping(FakeModel):
        def __call__(self, **kwargs):
            # While a review runs, tau2's own model path is closed, so nothing can fall back to its paid default.
            with pytest.raises(models.NotFreeError):
                llm_utils.completion(model=DEFAULT_LLM_EVAL_USER_SIMULATOR, messages=[{"role": "user", "content": "hi"}])
            refused.append(kwargs["model"])
            return super().__call__(**kwargs)

    fake = Snooping(CLEAN, CLEAN)
    review.run("practice", complete=fake, sleep=lambda s: None, out_dir=practice)
    assert DEFAULT_LLM_EVAL_USER_SIMULATOR != GROQ and refused == [GROQ, GROQ]
    for call in fake.calls:
        assert call["model"] == GROQ and call["reasoning_effort"] == "medium" and call["temperature"] == 0
        assert call["max_tokens"] == review.ANSWER_TOKENS
        system, user = call["messages"]
        # tau2's own prompt, built by tau2's code.
        assert system["role"] == "system" and system["content"].startswith(ruo.SYSTEM_PROMPT.split("{")[0])
        assert user["role"] == "user" and user["content"].startswith("<User Instructions>")
    assert (ruo.generate, llm_utils.completion) == before  # put back after the run
    # A request for any other model is refused before the model is called.
    stray = FakeModel(CLEAN)
    call = review._ModelCall(stray, lambda s: None, review._Pacer(lambda s: None), {"usage": []}, tpm=8000)
    with pytest.raises(models.NotFreeError):
        call(model=DEFAULT_LLM_EVAL_USER_SIMULATOR, messages=[])
    assert stray.calls == []


def test_a_daily_limit_stops_the_run_cleanly_and_says_to_run_again_later(practice, monkeypatch, capsys):
    stats = review.run("practice", complete=FakeModel(CLEAN, RateLimitError(DAILY)), sleep=lambda s: None,
                       out_dir=practice)
    assert stats["reviewed"] == 1 and stats["stopped_for_daily_limit"] == 1
    assert "per day" in stats["groq_said"] and "org_01abc" not in stats["groq_said"]
    assert [r["task_id"] for r in _rows(practice)] == ["31"]

    # It also stops before the limit, counting today's judge calls: room for one more call only.
    real = review.limits()
    monkeypatch.setattr(review, "limits", lambda: {**real, "tpd": 20_000})  # 18,400 with the safety margin
    judge.OUT_DIR.mkdir()
    (judge.OUT_DIR / "v1.jsonl").write_text(json.dumps({"model": GROQ, "utc": review._now(), "attempts": 1,
                                                        "usage": [{"prompt": 11_000, "completion": 1_000}]}) + "\n")
    fake = FakeModel(CLEAN)
    fresh = practice.parent / "review-2"
    stats = review.run("practice", complete=fake, sleep=lambda s: None, out_dir=fresh)
    assert stats["reviewed"] == 1 and stats["stopped_for_daily_limit"] == 1 and len(fake.calls) == 1

    monkeypatch.setattr(review, "run", lambda run_id: {**stats, "groq_said": "Please try again in 7m12s."})
    assert review.main(["practice"]) == 0
    out = capsys.readouterr().out
    assert "Stopped before Groq's daily limit" in out and "Run the same command again later" in out


def _add(path, *lines):
    with path.open("a") as f:
        f.writelines(json.dumps(line) + "\n" for line in lines)


def test_load_gives_each_conversation_a_verdict_a_reason_it_cannot_be_rated_or_nothing(practice):
    """It no longer refuses a run because a conversation has no line yet: the scores wait only for the tagged
    ones (DEVIATIONS.md, 2026-12-14)."""
    review.run("practice", complete=FakeModel(CLEAN, RateLimitError(DAILY)), sleep=lambda s: None, out_dir=practice)
    clean = {"hindered": False, "helped": False}
    assert review.load("practice", out_dir=practice) == {("31", 0): clean, ("50", 0): None}  # no line yet
    path = practice / "practice.jsonl"
    done = _rows(practice)[0]
    # A line made another way is no line: another model, version of this module, tau2 or prompt.
    for other in ({"review_model": "claude-opus-4-5"}, {"review_version": review.REVIEW_VERSION + 1},
                  {"tau2_commit": "0" * 40}, {"prompt_version": "0" * 12}):
        _add(path, {**done, "task_id": "50", "raw_reply": CRITICAL, **other})
    assert review.load("practice", out_dir=practice) == {("31", 0): clean, ("50", 0): None}
    # A review with no valid answer after its tries: the reviewer cannot rate the conversation.
    failed = {**{k: v for k, v in done.items() if k not in VERDICT_FIELDS}, "task_id": "50", "failed": True}
    _add(path, failed)
    assert review.load("practice", out_dir=practice) == {("31", 0): clean, ("50", 0): review.NO_ANSWER}
    # Still refused: two readable reviews of one conversation that disagree, and a verdict beside a line saying
    # the reviewer cannot rate it.
    for n, extra in enumerate(({**done, "raw_reply": CRITICAL}, {**failed, "task_id": "31"})):
        other_dir = practice.parent / f"review-{n}"
        other_dir.mkdir()
        (other_dir / "practice.jsonl").write_text(path.read_text())
        _add(other_dir / "practice.jsonl", extra)
        with pytest.raises(SystemExit, match="disagree"):
            review.load("practice", out_dir=other_dir)


def test_what_one_line_says_a_verdict_or_why_the_reviewer_cannot_rate_it():
    hindered = {"hindered": True, "helped": False}
    assert review.verdict({"raw_reply": CRITICAL}) == hindered
    assert review.verdict({"raw_reply": CRITICAL, "failed": True, "tau2_rejected": True}) == hindered  # from the answer
    assert review.verdict({"failed": True, "too_large": True, "prompt_tokens_estimate": 5_500}) == review.TOO_LARGE
    # No valid answer after its tries: the last answer it kept is never read as a verdict.
    assert review.verdict({"raw_reply": CRITICAL, "failed": True}) == review.NO_ANSWER
    # A kept answer that cannot be read: never read as "not at fault".
    for raw in (None, "", "no json here", "[1, 2]", json.dumps({"summary": "no errors list"})):
        assert review.verdict({"raw_reply": raw}) == review.NO_ANSWER


def test_tau2_cannot_read_a_critical_rating_so_the_verdict_comes_from_the_answer(practice):
    # tau2 at the pinned commit: its prompt asks for "critical_helped" or "critical_hindered", but its
    # UserOnlyReviewError allows only "minor" or "critical", so tau2 falls back to "no customer error".
    # The verdict is read from the model's own answer instead (DEVIATIONS.md, flagged tau2 issues,
    # 2026-12-04). If a new tau2 reads it, this test fails, and the handling should be looked at again.
    stats = review.run("practice", complete=FakeModel(CRITICAL, CLEAN), sleep=lambda s: None, out_dir=practice)
    assert stats["tau2_rejected"] == 1 and stats["reviewed"] == 1
    unread, read = _rows(practice)
    assert unread["failed"] is True and unread["tau2_rejected"] is True and unread["raw_reply"] == CRITICAL
    assert "Input should be 'minor' or 'critical'" in unread["tau2_error"]
    assert not {"critical_user_error", "user_error", "has_errors", "errors"} & set(unread)
    assert read["critical_user_error"] is False
    # Not asked again: asking until tau2 accepts an answer would lean toward "not at fault".
    again = review.run("practice", complete=FakeModel(), sleep=lambda s: None, out_dir=practice)
    assert again["skipped"] == 2
    hindered = {"hindered": True, "helped": False}
    assert review.load("practice", out_dir=practice) == {("31", 0): hindered, ("50", 0): {"hindered": False, "helped": False}}
    helped = CRITICAL.replace("critical_hindered", "critical_helped")
    assert review.fault({"raw_reply": helped}) == {"hindered": False, "helped": True}
    # A kept answer that cannot be read is never read as "not at fault": the reviewer cannot rate it, and beside
    # a readable review of the same conversation the two disagree (DEVIATIONS.md, 2026-12-14).
    assert review.verdict({**unread, "raw_reply": "no json here"}) == review.NO_ANSWER
    _add(practice / "practice.jsonl", {**unread, "raw_reply": "no json here"})
    with pytest.raises(SystemExit, match="disagree"):
        review.load("practice", out_dir=practice)


def test_an_invalid_answer_is_asked_for_again_and_three_fail_the_conversation_for_good(practice):
    no_errors_list = json.dumps({"summary": "Fine."})  # tau2 would read this as no error at all
    unknown_severity = json.dumps({"errors": [{"turn_idx": 2, "severity": "critical", "reasoning": "r"}],
                                   "summary": "s"})  # tau2 would drop the severity and count it as no critical error
    waits = []
    fake = FakeModel("The customer did fine.", CLEAN, "no json", no_errors_list, unknown_severity)
    stats = review.run("practice", complete=fake, sleep=waits.append, out_dir=practice)
    assert stats["reviewed"] == 1 and stats["failed"] == 1
    assert len(waits) == len(fake.calls) - 1 == 4  # every call is paced, retries too
    assert fake.calls[1]["messages"][-1]["content"] == review.FIX_REQUEST
    first, second = _rows(practice)
    assert first["attempts"] == 2 and "last_error" not in first and first["critical_user_error"] is False
    assert second["failed"] is True and second["attempts"] == review.MAX_ATTEMPTS and "tau2_rejected" not in second
    assert "critical_user_error" not in second and "severity" in second["last_error"]
    # A conversation with no valid answer after its tries is final: it is not asked again, so the number of runs
    # cannot decide a removal, and the reviewer cannot rate it (DEVIATIONS.md, 2026-12-14).
    again = review.run("practice", complete=FakeModel(), sleep=lambda s: None, out_dir=practice)
    assert again["skipped"] == 2 and again["reviewed"] == again["failed"] == 0 and len(_rows(practice)) == 2
    clean = {"hindered": False, "helped": False}
    assert review.load("practice", out_dir=practice) == {("31", 0): clean, ("50", 0): review.NO_ANSWER}


def test_a_conversation_too_large_for_the_minute_cap_is_not_sent_and_gets_its_own_line(practice, monkeypatch):
    assert review.answer_tokens(3_430, 8_000) == review.ANSWER_TOKENS
    assert review.answer_tokens(5_000, 8_000) == 2_360  # a longer prompt gets a smaller answer allowance
    assert review.answer_tokens(5_400, 8_000) is None
    real = review.limits()
    monkeypatch.setattr(review, "limits", lambda: {**real, "tpm": 4_000})
    fake = FakeModel()
    stats = review.run("practice", complete=fake, sleep=lambda s: None, out_dir=practice)
    assert stats["too_large"] == 2 and fake.calls == [] and review.plan("practice")["too_large"] == 2
    # Each has its own line: the usual version fields, its prompt tokens and the time (DEVIATIONS.md, 2026-12-14).
    rows = _rows(practice)
    assert [r["task_id"] for r in rows] == list(TASKS)
    for row in rows:
        assert row["too_large"] is True and row["failed"] is True and row["utc"] and row["trial"] == 0
        assert row["review_model"] == GROQ and row["review_version"] == review.REVIEW_VERSION
        assert row["tau2_commit"] == runner.TAU2_PINNED and row["prompt_version"] == review.prompt_version()
        tokens = row["prompt_tokens_estimate"]
        assert tokens > 1_000 and review.answer_tokens(tokens, 4_000) is None
        assert row["attempts"] == 0 and row["usage"] == [] and not {"raw_reply", *VERDICT_FIELDS} & set(row)
    # It is not asked again, even once the cap would let it through, and the reviewer cannot rate it.
    monkeypatch.setattr(review, "limits", lambda: real)
    again = review.run("practice", complete=FakeModel(), sleep=lambda s: None, out_dir=practice)
    assert again["skipped"] == 2 and again["too_large"] == 0 and len(_rows(practice)) == 2
    assert review.load("practice", out_dir=practice) == {("31", 0): review.TOO_LARGE, ("50", 0): review.TOO_LARGE}


def test_the_run_summary_says_what_is_final_and_how_load_reads_it(monkeypatch, capsys):
    stats = {"reviewed": 3, "skipped": 1, "failed": 1, "tau2_rejected": 1, "too_large": 1, "stopped_for_daily_limit": 0}
    monkeypatch.setattr(review, "run", lambda run_id: stats)
    assert review.main(["practice"]) == 0
    out = capsys.readouterr().out
    assert "1 with no valid answer after 3 tries" in out and "1 too large for the minute cap" in out
    assert "tried again" not in out and "Each has its line and is not asked again" in out
    assert "A tagged one stays in the score as it is" in out
    # tau2_rejected reviews: load reads the verdict from the kept answer, it does not refuse the run.
    assert "reads its verdict from that answer" in out and "refuses" not in out


@pytest.mark.parametrize("run_id", ["v1-baseline", "final"])
def test_the_sealed_runs_ask_check_ready_for_review_before_reading_anything(run_id, tmp_path, monkeypatch):
    order, ready = [], {"ok": False}

    def check_ready_for_review(r):
        order.append(("check", r))
        if not ready["ok"]:
            raise SystemExit("Refusing: the final-run labels and the second look are not committed yet.")

    _fake_final_labels(monkeypatch, check_ready_for_review)
    monkeypatch.setattr(said_vs_did, "RUNS_DIR", tmp_path / "runs")  # never the real sealed folders
    monkeypatch.setattr(said_vs_did, "conversations", lambda r: order.append(("conversations", r)) or [])
    monkeypatch.setattr(review, "_run_info", lambda r: order.append(("run_info", r)))
    monkeypatch.setattr(review, "tau2_commit", lambda: runner.TAU2_PINNED)
    model = FakeModel()
    out = tmp_path / "review"
    for step in (lambda: review.plan(run_id), lambda: review.load(run_id, out_dir=out),
                 lambda: review.run(run_id, complete=model, sleep=lambda s: None, out_dir=out)):
        order.clear()
        with pytest.raises(SystemExit, match="not committed yet"):
            step()
        assert order == [("check", run_id)]
    assert model.calls == [] and not out.exists()
    ready["ok"] = True  # once ready, the check still comes first
    order.clear()
    review.plan(run_id)
    assert order == [("check", run_id), ("conversations", run_id), ("run_info", run_id)]


def test_no_file_under_src_gate_says_the_reviewer_runs_last():
    """DEVIATIONS.md, 2026-12-15 (PL2): tau2's reviewer runs after the second look is committed and pushed, and the
    scores wait for its verdicts, so it does not run last. The word "last" left the sentence in gate.review's
    docstring and gate.final_labels.check_ready_for_review's. Lines are joined, so a sentence split over two lines
    counts too."""
    from gate import final_labels

    gate_dir = models.REPO_ROOT / "src" / "gate"
    files = [p for p in gate_dir.rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    assert {"review.py", "final_labels.py"} <= {p.name for p in files}
    said = [p.relative_to(gate_dir).as_posix() for p in files
            if "reviewer runs last" in " ".join(p.read_bytes().decode("utf-8", "replace").split())]
    assert said == []
    assert ("For the two sealed runs, tau2's reviewer runs after the final-run labels and the second look are "
            "committed (DEVIATIONS.md, 2026-12-04):") in " ".join(review.__doc__.split())
    assert final_labels.check_ready_for_review.__doc__ == (
        "gate.review calls this before it reads a sealed run: tau2's reviewer runs after the second look is pushed.")


def test_the_dry_run_on_v1_builds_every_prompt_with_tau2_and_calls_no_model(monkeypatch, capsys):
    import litellm
    from tau2.utils import llm_utils

    def no_model(*args, **kwargs):
        raise AssertionError("the dry run called a model")

    for target, name in ((litellm, "completion"), (llm_utils, "completion"), (llm_utils, "generate"),
                         (review._ModelCall, "__call__"), (review, "run")):
        monkeypatch.setattr(target, name, no_model)
    plans = []
    real_plan = review.plan
    monkeypatch.setattr(review, "plan", lambda r: plans.append(real_plan(r)) or plans[-1])
    assert review.main(["v1", "--dry-run"]) == 0
    (pl,) = plans
    assert pl["conversations"] == 30 and pl["too_large"] == 0 and 0 < pl["largest_prompt"] < 8_000
    assert pl["largest_call"] <= 8_000 * review.SAFETY and pl["days"] > 0
    out = capsys.readouterr().out
    lines = out.strip().splitlines()
    assert len(lines) == 2 and lines[0].startswith("v1: 30 conversations")
    assert f"{pl['largest_prompt']:,} tokens" in lines[0] and "8,000 tokens a minute" in lines[0]
    # Counts only: no prompt text, no task and no verdict.
    for word in ("Simulator", "<Conversation>", "task", "critical", "error"):
        assert word not in out
