"""Safety checks for the runner: free-model list, config rules, backoff, quota stop, ledger."""

import csv
import gzip
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import litellm
import pytest

from gate import ledger, llm_patch
from gate.models import NotFreeError, check_free
from gate.runner import fit_to_limits, load_spec

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(autouse=True)
def _reset_patch_state():
    llm_patch.QUOTA_STOP.clear()
    llm_patch.STOP_REASON.clear()
    llm_patch.STATS.clear()
    yield
    llm_patch.QUOTA_STOP.clear()
    llm_patch.STOP_REASON.clear()


def _rate_limit(msg: str) -> litellm.RateLimitError:
    return litellm.RateLimitError(message=msg, llm_provider="groq", model="openai/gpt-oss-120b")


def _gemini_429(quota_id: str, limit: int, retry: str = "34s") -> litellm.RateLimitError:
    body = (
        'GeminiException - {"error": {"code": 429, "message": "You exceeded your current quota, please check '
        "your plan and billing details. * Quota exceeded for metric: "
        f"generativelanguage.googleapis.com/generate_content_free_tier_requests, limit: {limit}, "
        f'model: gemma-4-31b-it", "status": "RESOURCE_EXHAUSTED", "details": [{{"quotaId": "{quota_id}"}}, '
        f'{{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "{retry}"}}]}}}}'
    )
    return litellm.RateLimitError(message=body, llm_provider="gemini", model="gemma-4-31b-it")


# ----------------------------------------------------------------- free models


def test_tau2_paid_defaults_are_rejected():
    with pytest.raises(NotFreeError) as e:
        check_free(["groq/openai/gpt-oss-120b", "gpt-4.1-2025-04-14"])
    assert "gpt-4.1-2025-04-14" in str(e.value)


def test_free_models_pass():
    check_free(["groq/openai/gpt-oss-120b", "groq/openai/gpt-oss-20b"])


def test_gemma_agent_models_are_on_the_free_list():
    check_free(["gemini/gemma-4-31b-it", "gemini/gemma-4-26b-a4b-it"])


def test_one_provider_per_run(tmp_path):
    p = tmp_path / "mixed.yaml"
    p.write_text(
        "run_id: mixed\npurpose: test\nsplit: train\nnum_tasks: 1\n"
        "agent: {model: gemini/gemma-4-31b-it}\nuser: {model: groq/openai/gpt-oss-20b}\n"
    )
    with pytest.raises(ValueError, match="one provider per run"):
        load_spec(p)


def test_smoke_config_is_valid_and_free():
    spec = load_spec(Path("configs/smoke.yaml"))
    assert spec.split == "train"
    check_free(spec.model_ids())


def test_run_id_must_match_file_name(tmp_path):
    p = tmp_path / "other.yaml"
    shutil.copy("configs/smoke.yaml", p)
    with pytest.raises(ValueError, match="must match the file name"):
        load_spec(p)


def test_task_ids_and_num_tasks_are_exclusive(tmp_path):
    p = tmp_path / "smoke.yaml"
    p.write_text(Path("configs/smoke.yaml").read_text() + "task_ids: ['0']\n")
    with pytest.raises(ValueError, match="not both"):
        load_spec(p)


# ----------------------------------------------------------------- backoff


def test_backoff_retries_then_succeeds():
    calls, sleeps = [], []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise _rate_limit("Rate limit reached on tokens per minute (TPM): Limit 8000")
        return "ok"

    assert llm_patch.with_backoff(flaky, sleep=sleeps.append)() == "ok"
    assert len(calls) == 3 and len(sleeps) == 2
    assert sleeps[1] > 0


def test_daily_cap_stops_the_run_and_later_calls_fail_fast():
    calls = []

    def capped():
        calls.append(1)
        raise _rate_limit("Rate limit reached on tokens per day (TPD): Limit 200000, Used 199000")

    wrapped = llm_patch.with_backoff(capped, sleep=lambda s: None)
    with pytest.raises(llm_patch.QuotaStop, match="daily_cap"):
        wrapped()
    with pytest.raises(llm_patch.QuotaStop):
        wrapped()
    assert len(calls) == 1  # the second call never reached the provider


def test_quota_stop_is_tau2_non_retryable():
    from tau2.utils.errors import NonRetryableError

    assert issubclass(llm_patch.QuotaStop, NonRetryableError)


def test_request_too_large_stops_the_run():
    def too_big():
        raise _rate_limit("Request too large for model on tokens per minute (TPM): Limit 8000, Requested 9500")

    with pytest.raises(llm_patch.QuotaStop, match="too_large"):
        llm_patch.with_backoff(too_big, sleep=lambda s: None)()


def test_bad_api_key_stops_the_run_without_retries():
    calls = []

    def bad_key():
        calls.append(1)
        raise litellm.BadRequestError(
            message='GroqException - {"error":{"message":"Invalid API Key","code":"invalid_api_key"}}',
            model="openai/gpt-oss-120b",
            llm_provider="groq",
        )

    with pytest.raises(llm_patch.QuotaStop, match="auth"):
        llm_patch.with_backoff(bad_key, sleep=lambda s: None)()
    assert len(calls) == 1


def test_gemini_daily_quota_stops_the_run():
    def capped():
        raise _gemini_429("GenerateRequestsPerDayPerProjectPerModel-FreeTier", 14400)

    with pytest.raises(llm_patch.QuotaStop, match="daily_cap"):
        llm_patch.with_backoff(capped, sleep=lambda s: None)()


def test_gemini_per_minute_quota_waits_as_long_as_asked():
    calls, sleeps = [], []

    def busy():
        calls.append(1)
        if len(calls) == 1:
            raise _gemini_429("GenerateContentInputTokensPerModelPerMinute-FreeTier", 15000, retry="34s")
        return "ok"

    assert llm_patch.with_backoff(busy, sleep=sleeps.append)() == "ok"
    assert sleeps and sleeps[0] >= 35


def test_gemini_model_with_no_free_quota_stops_the_run():
    def no_quota():
        raise _gemini_429("GenerateRequestsPerMinutePerProjectPerModel-FreeTier", 0)

    with pytest.raises(llm_patch.QuotaStop, match="no_free_quota"):
        llm_patch.with_backoff(no_quota, sleep=lambda s: None)()


def test_gemini_bad_key_stops_the_run():
    def bad_key():
        raise litellm.BadRequestError(
            message='GeminiException - {"error": {"code": 400, "message": "API key not valid. Please pass a '
                    'valid API key.", "status": "INVALID_ARGUMENT", "details": [{"reason": "API_KEY_INVALID"}]}}',
            model="gemma-4-31b-it",
            llm_provider="gemini",
        )

    with pytest.raises(llm_patch.QuotaStop, match="auth"):
        llm_patch.with_backoff(bad_key, sleep=lambda s: None)()


def test_gemini_input_too_long_stops_the_run():
    def too_long():
        raise litellm.BadRequestError(
            message="GeminiException - The input token count (300000) exceeds the maximum number of tokens "
                    "allowed (262144).",
            model="gemma-4-31b-it",
            llm_provider="gemini",
        )

    with pytest.raises(llm_patch.QuotaStop, match="too_large"):
        llm_patch.with_backoff(too_long, sleep=lambda s: None)()


def test_busy_and_rate_limited_errors_are_counted_apart():
    busy = litellm.ServiceUnavailableError(
        message='GeminiException - {"error": {"code": 503, "message": "This model is currently experiencing '
                'high demand.", "status": "UNAVAILABLE"}}',
        llm_provider="gemini", model="gemma-4-31b-it",
    )
    per_minute = _rate_limit("Rate limit reached on tokens per minute (TPM): Limit 8000")
    assert llm_patch.classify(busy) == "busy"
    assert llm_patch.classify(per_minute) == "rate_limited"

    calls = []

    def flaky():
        calls.append(1)
        if len(calls) == 1:
            raise busy
        if len(calls) == 2:
            raise per_minute
        return "ok"

    assert llm_patch.with_backoff(flaky, sleep=lambda s: None)() == "ok"
    assert llm_patch.STATS["api_error_busy"] == 1 and llm_patch.STATS["api_error_rate_limited"] == 1


def test_groq_retry_hint_with_minutes():
    exc = _rate_limit("Rate limit reached on tokens per minute (TPM). Please try again in 1m26.4s.")
    assert llm_patch.retry_hint_seconds(exc) == pytest.approx(86.4)


def test_unrelated_errors_are_not_retried():
    calls = []

    def bad():
        calls.append(1)
        raise ValueError("bad tool schema")

    with pytest.raises(ValueError):
        llm_patch.with_backoff(bad, sleep=lambda s: None)()
    assert len(calls) == 1


# ----------------------------------------------------------------- plan math


def test_fit_flags_requests_over_the_per_minute_cap():
    # Groq's free tier: a 10,575-token request can never fit under 8,000 tokens a minute.
    fit = fit_to_limits(205, 57_118, 12, 10_575, {"rpm": 30, "tpm": 8000, "rpd": 1000, "tpd": 200_000})
    assert fit["warnings"] and "8,000" in fit["warnings"][0]


def test_fit_math_uses_the_tightest_limit():
    fit = fit_to_limits(205, 57_118, 12, 10_575, {"rpm": 30, "tpm": 15_000, "rpd": 14_400})
    assert fit["minutes_per_conv"] == pytest.approx(57_118 / 15_000)  # tokens bind, not requests
    assert fit["conv_per_day"] == pytest.approx(1440 / (57_118 / 15_000))
    assert fit["warnings"] == [] and fit["missing"] == []


def test_fit_warns_when_the_largest_request_is_near_the_cap():
    # Gemma 4 31B: 10,575 published tokens x 1.43 tokenizer ratio, against a 16,000 cap.
    fit = fit_to_limits(205, 57_118 * 1.43, 12, 10_575 * 1.43, {"rpm": 30, "tpm": 16_000, "rpd": 14_400})
    assert len(fit["warnings"]) == 1 and "within 10%" in fit["warnings"][0]


def test_user_simulator_model_is_on_the_free_list():
    check_free(["gemini/gemini-3.5-flash-lite"])


def test_fit_reports_unknown_limits():
    fit = fit_to_limits(3, 57_118, 12, 10_575, {})
    assert fit["minutes_per_conv"] is None and fit["missing"] == ["rpm", "tpm", "rpd"]


# ----------------------------------------------------------------- usage


def test_usage_keeps_cached_and_reasoning_tokens_and_headers():
    usage = SimpleNamespace(
        prompt_tokens=9000,
        completion_tokens=150,
        prompt_tokens_details=SimpleNamespace(cached_tokens=8000),
        completion_tokens_details=SimpleNamespace(reasoning_tokens=60),
    )
    response = SimpleNamespace(
        usage=usage,
        _hidden_params={"additional_headers": {"x-ratelimit-remaining-tokens": "7000", "date": "x"}},
    )
    out = llm_patch.usage_with_cache(response)
    assert out["cached_tokens"] == 8000 and out["reasoning_tokens"] == 60
    assert out["ratelimit"] == {"x-ratelimit-remaining-tokens": "7000"}


# ----------------------------------------------------------------- ledger


def test_run_outputs_and_totals(tmp_path):
    rows = ledger.write_run_outputs("fixture", FIXTURES / "results_min.json", tmp_path)
    assert {p.name for p in (tmp_path / "tasks").iterdir()} == {"0.json.gz", "1.json.gz"}
    with gzip.open(tmp_path / "tasks" / "0.json.gz", "rt") as f:
        assert json.load(f)["simulations"][0]["id"] == "sim-a"
    with (tmp_path / "conversations.csv").open() as f:
        assert len(list(csv.DictReader(f))) == 2

    tot = ledger.totals(rows)
    assert tot["conversations_done"] == 1 and tot["infra_errors"] == 1
    assert tot["agent_calls"] == 2
    assert tot["agent_cached_tokens"] == 8000
    # counted = prompt - cached + completion = 14000 - 8000 + 350
    assert tot["agent_counted_tokens"] == 6350
    assert tot["agent_max_prompt_tokens"] == 9000


def test_scrub_removes_local_paths_and_account_ids():
    from gate.models import REPO_ROOT

    text = (f'File "{REPO_ROOT}/src/gate/llm_patch.py", line 83; File "{Path.home()}/x.py"; '
            "organization `org_01abcdef2345gh` service tier `on_demand`")
    out = ledger.scrub(text)
    assert str(Path.home()) not in out and "org_01abcdef2345gh" not in out
    assert '"<repo>/src/gate/llm_patch.py"' in out and "org_[redacted]" in out


def test_stale_task_files_are_removed(tmp_path):
    (tmp_path / "tasks").mkdir()
    (tmp_path / "tasks" / "9.json.gz").write_bytes(b"old")
    ledger.write_run_outputs("fixture", FIXTURES / "results_min.json", tmp_path)
    assert {p.name for p in (tmp_path / "tasks").iterdir()} == {"0.json.gz", "1.json.gz"}


def test_ledger_note_is_scrubbed(tmp_path):
    path = tmp_path / "ledger.csv"
    ledger.append_ledger(path, {"run_id": "a", "note": "Request too large in organization `org_01abcdef2345gh`"})
    assert "org_01abcdef2345gh" not in path.read_text()


def test_ledger_appends_with_header(tmp_path):
    path = tmp_path / "ledger.csv"
    ledger.append_ledger(path, {"run_id": "a", "status": "complete"})
    ledger.append_ledger(path, {"run_id": "b", "status": "quota_stop"})
    with path.open() as f:
        rows = list(csv.DictReader(f))
    assert [r["run_id"] for r in rows] == ["a", "b"]


# ----------------------------------------------------------------- plan estimates from history


def test_plan_uses_the_latest_run_and_counts_cached_tokens(tmp_path, monkeypatch):
    from gate import runner

    path = tmp_path / "ledger.csv"
    common = {"agent_model": "gemini/gemma-4-31b-it", "user_model": "gemini/gemini-3.5-flash-lite"}
    ledger.append_ledger(path, {**common, "run_id": "old", "conversations_done": 3, "agent_calls": 18,
                                "agent_prompt_tokens": 90_000, "agent_cached_tokens": 30_000})
    ledger.append_ledger(path, {**common, "run_id": "new", "conversations_done": 3, "agent_calls": 30,
                                "agent_prompt_tokens": 210_000, "agent_cached_tokens": 90_000,
                                "agent_completion_tokens": 9_000, "agent_max_prompt_tokens": 9_700})
    monkeypatch.setattr(runner, "LEDGER_PATH", path)
    spec = runner.RunSpec(run_id="t", purpose="t", split="train", num_tasks=1,
                          agent={"model": common["agent_model"]}, user={"model": common["user_model"]})

    got = runner.history_per_conversation("agent", spec, {"tpm_counts": "input"})
    assert got["run_id"] == "new" and got["tokens_per_conv"] == 70_000 and got["calls_per_conv"] == 10
    assert got["max_request"] == 9_700
    # Groq-style limits: cached input does not count, output does.
    groq = runner.history_per_conversation(
        "agent", spec, {"tpm_counts": "total", "cached_tokens_count_toward_limits": False})
    assert groq["tokens_per_conv"] == (210_000 - 90_000 + 9_000) / 3
