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
from gate.runner import load_spec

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


# ----------------------------------------------------------------- free models


def test_tau2_paid_defaults_are_rejected():
    with pytest.raises(NotFreeError) as e:
        check_free(["groq/openai/gpt-oss-120b", "gpt-4.1-2025-04-14"])
    assert "gpt-4.1-2025-04-14" in str(e.value)


def test_free_models_pass():
    check_free(["groq/openai/gpt-oss-120b", "groq/openai/gpt-oss-20b"])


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


def test_unrelated_errors_are_not_retried():
    calls = []

    def bad():
        calls.append(1)
        raise ValueError("bad tool schema")

    with pytest.raises(ValueError):
        llm_patch.with_backoff(bad, sleep=lambda s: None)()
    assert len(calls) == 1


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


def test_ledger_appends_with_header(tmp_path):
    path = tmp_path / "ledger.csv"
    ledger.append_ledger(path, {"run_id": "a", "status": "complete"})
    ledger.append_ledger(path, {"run_id": "b", "status": "quota_stop"})
    with path.open() as f:
        rows = list(csv.DictReader(f))
    assert [r["run_id"] for r in rows] == ["a", "b"]
