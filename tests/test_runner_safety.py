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


def test_request_too_large_fails_only_its_conversation():
    # It can never pass, so it is not retried. It must not stop the run either: a stop would replay
    # the same conversation on every resume, and the run would never finish.
    calls = []

    def too_big():
        calls.append(1)
        raise _rate_limit("Request too large for model on tokens per minute (TPM): Limit 8000, Requested 9500")

    with pytest.raises(litellm.RateLimitError):
        llm_patch.with_backoff(too_big, sleep=lambda s: None)()
    assert len(calls) == 1
    assert not llm_patch.QUOTA_STOP.is_set()
    assert llm_patch.STATS["api_error_too_large"] == 1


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


def test_gemini_input_too_long_fails_only_its_conversation():
    def too_long():
        raise litellm.BadRequestError(
            message="GeminiException - The input token count (300000) exceeds the maximum number of tokens "
                    "allowed (262144).",
            model="gemma-4-31b-it",
            llm_provider="gemini",
        )

    with pytest.raises(litellm.BadRequestError):
        llm_patch.with_backoff(too_long, sleep=lambda s: None)()
    assert not llm_patch.QUOTA_STOP.is_set()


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


# Seen in v1 on Nov 30, 2026 (DEVIATIONS.md). The tests below send Google's replies through the installed LiteLLM.


def _litellm_reply(status: int, body: str) -> Exception:
    """The exception the installed LiteLLM raises when Google's address answers with this status and text."""
    import httpx
    from litellm.llms.custom_httpx.http_handler import HTTPHandler

    reply = httpx.MockTransport(lambda request: httpx.Response(status, text=body, request=request))
    with pytest.raises(Exception) as e:
        litellm.completion(model="gemini/gemma-4-31b-it", messages=[{"role": "user", "content": "hi"}],
                           api_key="FAKEKEY0000test0000", client=HTTPHandler(client=httpx.Client(transport=reply)),
                           num_retries=0)
    return e.value


def _litellm_error_for(status: int, state: str, message: str, details: list | None = None) -> Exception:
    """The exception the installed LiteLLM raises when Google answers with this error."""
    body = json.dumps({"error": {"code": status, "message": message, "status": state, "details": details or []}}, indent=2)
    return _litellm_reply(status, body)


def _v1_429(wait: str, quota_id: str = "GenerateContentInputTokensPerModelPerMinute-FreeTier") -> Exception:
    return _litellm_error_for(
        429, "RESOURCE_EXHAUSTED",
        "You exceeded your current quota, please check your plan and billing details.\n* Quota exceeded for metric: "
        "generativelanguage.googleapis.com/generate_content_free_tier_input_token_count, limit: 16000, model: "
        f"gemma-4-31b\nPlease retry in {wait}s.",
        [{"@type": "type.googleapis.com/google.rpc.QuotaFailure", "violations": [{"quotaId": quota_id}]},
         {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": f"{int(float(wait))}s"}],
    )


def _busy_503() -> Exception:
    return _litellm_error_for(503, "UNAVAILABLE", "This model is currently experiencing high demand. Spikes in demand "
                                                  "are usually temporary. Please try again later.")


@pytest.mark.parametrize("wait, seconds", [("18.764474034", 18.76), ("37.685766403", 37.69)])
def test_per_minute_429_with_403_in_its_wait_time_is_waited_out(wait, seconds):
    exc = _v1_429(wait)
    assert type(exc) is litellm.BadRequestError  # LiteLLM took the digits "403" for HTTP 403
    assert llm_patch.classify(exc) == "rate_limited"
    calls, sleeps = [], []

    def flaky():
        calls.append(1)
        if len(calls) == 1:
            raise exc
        return "ok"

    assert llm_patch.with_backoff(flaky, sleep=sleeps.append)() == "ok"
    assert len(calls) == 2 and sleeps[0] == pytest.approx(seconds + 1.0, abs=1.0)
    assert llm_patch.STATS["api_error_rate_limited"] == 1 and llm_patch.STATS["api_error_fatal"] == 0


def test_daily_cap_with_403_in_its_wait_time_still_stops_the_run():
    exc = _v1_429("18.764474034", "GenerateRequestsPerDayPerProjectPerModel-FreeTier")
    assert type(exc) is litellm.BadRequestError

    def capped():
        raise exc

    with pytest.raises(llm_patch.QuotaStop, match="daily_cap"):
        llm_patch.with_backoff(capped, sleep=lambda s: None)()


def test_an_ordinary_429_is_still_a_rate_limit():
    exc = _v1_429("18.764474134")
    assert type(exc) is litellm.RateLimitError and llm_patch.classify(exc) == "rate_limited"


# Google account errors stop the run, like a bad key (DEVIATIONS.md, 2026-12-14). Each one is made by the installed
# LiteLLM, and the second item is the exception class it raises.
ACCOUNT_ERRORS = {
    "403 PERMISSION_DENIED": (
        lambda: _litellm_error_for(403, "PERMISSION_DENIED", "The caller does not have permission"),
        litellm.BadRequestError),
    "404 NOT_FOUND": (
        lambda: _litellm_error_for(404, "NOT_FOUND", "models/gemma-4-31b-it is not found for API version v1beta, or "
                                   "is not supported for generateContent. Call ListModels to see the list of "
                                   "available models and their supported methods."),
        litellm.NotFoundError),
    "400 FAILED_PRECONDITION, user location": (
        lambda: _litellm_error_for(400, "FAILED_PRECONDITION", "User location is not supported for the API use."),
        litellm.BadRequestError),
    "400 FAILED_PRECONDITION, country": (
        lambda: _litellm_error_for(400, "FAILED_PRECONDITION", "Gemini API free tier is not available in your "
                                   "country. Please enable billing on your project in Google AI Studio."),
        litellm.BadRequestError),
}


@pytest.mark.parametrize("name", list(ACCOUNT_ERRORS))
def test_a_google_account_error_stops_the_run_and_later_calls_stop_at_once(name):
    make, cls = ACCOUNT_ERRORS[name]
    exc = make()
    assert type(exc) is cls and llm_patch.classify(exc) == "account"
    first = _fails([exc])
    with pytest.raises(llm_patch.QuotaStop, match="^account: ") as raised:
        llm_patch.with_backoff(first, sleep=lambda s: None, busy_attempts=llm_patch.BUSY_ATTEMPTS)()
    assert first.calls == 1 and raised.value.gate_kind == "account"  # not retried
    assert "FAKEKEY" not in str(raised.value)
    assert llm_patch.QUOTA_STOP.is_set() and llm_patch.STATS["api_error_account"] == 1
    later = _fails([])
    with pytest.raises(llm_patch.QuotaStop, match="^account: ") as again:  # every later call, before the model
        llm_patch.with_backoff(later, sleep=lambda s: None)()
    assert later.calls == 0 and again.value.gate_kind == "account"


def test_the_kinds_checked_before_account_still_win():
    """Made-up mixes: a 403 that also says the key is bad, or that the model has no free quota, keeps that kind."""
    bad_key = _litellm_error_for(403, "PERMISSION_DENIED", "API key not valid. Please pass a valid API key.")
    no_quota = _litellm_error_for(403, "PERMISSION_DENIED", "Quota exceeded for metric: generativelanguage."
                                  "googleapis.com/generate_content_free_tier_requests, limit: 0, model: gemma-4-31b")
    assert type(bad_key) is litellm.AuthenticationError and llm_patch.classify(bad_key) == "auth"
    assert type(no_quota) is litellm.BadRequestError and llm_patch.classify(no_quota) == "no_free_quota"


def test_other_bad_requests_and_a_404_without_google_s_status_still_fail_at_once():
    invalid = _litellm_error_for(400, "INVALID_ARGUMENT", "Request contains an invalid argument.")
    precondition = _litellm_error_for(400, "FAILED_PRECONDITION", "Precondition check failed.")  # no location words
    country = _litellm_error_for(400, "INVALID_ARGUMENT", "Not available in your country.")  # not FAILED_PRECONDITION
    plain_404 = _litellm_reply(404, "Not Found")  # no Google error body, so no NOT_FOUND status
    quoted = litellm.BadRequestError(message='the text quotes "code": 429 but Google sent no status',
                                     model="gemma-4-31b-it", llm_provider="gemini")
    digits = litellm.BadRequestError(message='the text quotes "code": 403 and PERMISSION_DENIED, but not as '
                                             "Google's status", model="gemma-4-31b-it", llm_provider="gemini")
    assert type(plain_404) is litellm.NotFoundError
    for exc in (invalid, precondition, country, plain_404, quoted, digits):
        calls = []

        def bad():
            calls.append(1)
            raise exc

        assert llm_patch.classify(exc) == "fatal"
        with pytest.raises(type(exc)):
            llm_patch.with_backoff(bad, sleep=lambda s: None, busy_attempts=llm_patch.BUSY_ATTEMPTS)()
        assert len(calls) == 1
    assert not llm_patch.QUOTA_STOP.is_set()
    # A 429 with "403" in its wait time is still a rate limit, waited out as before (test above).
    assert llm_patch.classify(_v1_429("18.764474034")) == "rate_limited"


def _fails(errors: list[Exception]):
    """A call that raises these errors in order, then succeeds. Counts its calls in .calls."""
    def fn(*args, **kwargs):
        fn.calls += 1
        fn.kwargs = kwargs
        if fn.calls <= len(errors):
            raise errors[fn.calls - 1]
        return "ok"

    fn.calls = 0
    fn.kwargs = {}
    return fn


# Two ways Google says it is overloaded. LiteLLM raises a different exception for the second one, and the
# third 503 has no word in it that says so.
OVERLOADS = {
    "high demand": _busy_503,
    "overloaded": lambda: _litellm_error_for(503, "UNAVAILABLE", "The model is overloaded. Please try again later."),
    "503 only": lambda: _litellm_error_for(503, "UNAVAILABLE", "The service is currently unavailable."),
}


def test_litellm_raises_different_exceptions_for_an_overload():
    kinds = {name: type(make()).__name__ for name, make in OVERLOADS.items()}
    assert kinds == {"high demand": "ServiceUnavailableError", "overloaded": "InternalServerError",
                     "503 only": "ServiceUnavailableError"}


@pytest.mark.parametrize("name", list(OVERLOADS))
def test_an_overloaded_provider_gets_20_attempts(name):
    busy = OVERLOADS[name]()
    assert llm_patch.classify(busy) == "busy" and llm_patch.overloaded(busy)
    sleeps = []
    fn = _fails([busy] * (llm_patch.BUSY_ATTEMPTS - 1))
    assert llm_patch.with_backoff(fn, sleep=sleeps.append, busy_attempts=llm_patch.BUSY_ATTEMPTS)() == "ok"
    assert fn.calls == 20 and len(sleeps) == 19
    assert 14 * 60 <= sum(sleeps) <= 28.2 * 60 and max(sleeps) <= 120

    fn = _fails([busy] * 100)
    with pytest.raises(type(busy)):
        llm_patch.with_backoff(fn, sleep=lambda s: None, busy_attempts=llm_patch.BUSY_ATTEMPTS)()
    assert fn.calls == 20


def test_a_429_for_lack_of_capacity_counts_as_an_overload():
    exc = _litellm_error_for(429, "RESOURCE_EXHAUSTED", "Resource exhausted: out of capacity. Please try again later.")
    assert llm_patch.classify(exc) == "busy"
    fn = _fails([exc] * 100)
    with pytest.raises(type(exc)):
        llm_patch.with_backoff(fn, sleep=lambda s: None, busy_attempts=llm_patch.BUSY_ATTEMPTS)()
    assert fn.calls == 20


def test_a_daily_cap_during_an_overload_stops_the_run():
    fn = _fails([_busy_503()] * 15 + [_v1_429("18.7", "GenerateRequestsPerDayPerProjectPerModel-FreeTier")])
    with pytest.raises(llm_patch.QuotaStop, match="daily_cap"):
        llm_patch.with_backoff(fn, sleep=lambda s: None, busy_attempts=llm_patch.BUSY_ATTEMPTS)()
    assert fn.calls == 16


@pytest.mark.parametrize("kind", ["rate_limited", "busy"])
def test_every_other_error_keeps_12_attempts(kind):
    exc = {
        "rate_limited": lambda: _v1_429("18.764474134"),
        # A plain 500 counts as busy in the stats, but can come back for the same request every time.
        "busy": lambda: _litellm_error_for(500, "INTERNAL", "An internal error has occurred."),
    }[kind]()
    assert llm_patch.classify(exc) == kind
    fn = _fails([exc] * 100)
    with pytest.raises(type(exc)) as raised:
        llm_patch.with_backoff(fn, sleep=lambda s: None, busy_attempts=llm_patch.BUSY_ATTEMPTS)()
    assert fn.calls == 12
    assert raised.value.gate_kind == kind  # for the attempt log and the rerun check
    assert not llm_patch.QUOTA_STOP.is_set()  # only this conversation's attempt fails


@pytest.mark.parametrize("error", [
    lambda: litellm.APIConnectionError(message="GeminiException - [Errno 8] nodename nor servname provided",
                                       llm_provider="gemini", model="m"),
    lambda: litellm.Timeout(message="Request timed out", model="m", llm_provider="gemini"),
])
def test_a_lost_connection_that_outlasts_its_retries_stops_the_run_as_an_interrupt(error):
    """A sleeping Mac or a dropped network is not a failure of the conversation (DEVIATIONS.md, 2026-12-04)."""
    from tau2.utils.errors import NonRetryableError

    exc = error()
    assert llm_patch.classify(exc) == "retryable"
    assert llm_patch.with_backoff(_fails([exc] * 11), sleep=lambda s: None)() == "ok"  # retried as before
    fn = _fails([exc] * 100)
    with pytest.raises(llm_patch.NetworkStop, match="network") as raised:
        llm_patch.with_backoff(fn, sleep=lambda s: None, busy_attempts=llm_patch.BUSY_ATTEMPTS)()
    assert fn.calls == 12 and raised.value.gate_kind == "network"
    assert isinstance(raised.value, NonRetryableError)  # tau2 stops the run instead of retrying it
    later = _fails([])
    with pytest.raises(llm_patch.NetworkStop):  # the next call stops at once, before calling the model
        llm_patch.with_backoff(later, sleep=lambda s: None)()
    assert later.calls == 0


@pytest.mark.parametrize("error, kind", [
    (lambda: litellm.BadRequestError(message="GeminiException - The input token count (20000) exceeds the maximum "
                                     "number of tokens allowed", llm_provider="gemini", model="m"), "too_large"),
    (lambda: litellm.BadRequestError(message="GeminiException - Invalid JSON payload", llm_provider="gemini",
                                     model="m"), "fatal"),
])
def test_errors_raised_at_once_carry_their_kind(error, kind):
    fn = _fails([error()])
    with pytest.raises(litellm.BadRequestError) as raised:
        llm_patch.with_backoff(fn, sleep=lambda s: None)()
    assert fn.calls == 1 and raised.value.gate_kind == kind


def test_every_request_has_an_explicit_time_limit():
    fn = _fails([])
    llm_patch.with_timeout(fn)(model="m")
    assert fn.kwargs == {"model": "m", "timeout": llm_patch.REQUEST_TIMEOUT_S}
    llm_patch.with_timeout(fn)(model="m", timeout=5)  # a caller's own limit is kept
    assert fn.kwargs["timeout"] == 5
    assert llm_patch.REQUEST_TIMEOUT_S == 600.0  # LiteLLM 1.82.6's own default, so runs behave as the baseline


def test_without_busy_attempts_an_overloaded_provider_gets_12():
    fn = _fails([_busy_503()] * 100)
    with pytest.raises(litellm.ServiceUnavailableError):
        llm_patch.with_backoff(fn, sleep=lambda s: None)()
    assert fn.calls == 12


def test_overload_errors_do_not_use_up_the_attempts_of_other_errors():
    busy, limited = _busy_503(), _v1_429("18.764474134")
    fn = _fails([busy] * 19 + [limited] * 11)
    assert llm_patch.with_backoff(fn, sleep=lambda s: None, busy_attempts=llm_patch.BUSY_ATTEMPTS)() == "ok"
    fn = _fails([limited, busy] * 11 + [limited])
    with pytest.raises(litellm.RateLimitError):  # the 12th per-minute limit
        llm_patch.with_backoff(fn, sleep=lambda s: None, busy_attempts=llm_patch.BUSY_ATTEMPTS)()
    assert fn.calls == 23


def test_install_gives_tau2_calls_the_longer_wait(monkeypatch):
    import tau2.utils.llm_utils as llm_utils

    busy = _busy_503()
    fn = _fails([busy] * (llm_patch.BUSY_ATTEMPTS - 1))
    real = llm_patch.with_backoff
    monkeypatch.setattr(llm_patch, "with_backoff", lambda f, **kw: real(f, sleep=lambda s: None, **kw))
    monkeypatch.setattr(llm_utils, "completion", fn)
    monkeypatch.setattr(llm_utils, "get_response_usage", llm_utils.get_response_usage)
    monkeypatch.setattr(llm_patch, "_INSTALLED", False)
    llm_patch.install()
    assert llm_utils.completion is not fn
    assert llm_utils.completion() == "ok" and fn.calls == 20
    assert fn.kwargs["timeout"] == llm_patch.REQUEST_TIMEOUT_S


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


def test_scrub_removes_api_keys(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "FAKEKEYvalue0001")
    groq, google = "gsk_" + "a" * 30, "AIza" + "b" * 35
    text = ("GET https://generativelanguage.googleapis.com/v1beta/models/m:generateContent?key=FAKEKEYvalue0001"
            f"&alt=sse; 'x-goog-api-key': 'c3RpbGwgYSBrZXk'; Authorization: Bearer {groq}; key {google}; "
            "a bare FAKEKEYvalue0001")
    out = ledger.scrub(text)
    for secret in ("FAKEKEYvalue0001", "c3RpbGwgYSBrZXk", groq, google):
        assert secret not in out
    assert "?key=[redacted]&alt=sse" in out


def test_scrub_removes_google_project_numbers_and_other_local_paths():
    text = ('used in project 987654321098 before; "consumer": "projects/987654321098"; '
            '{\\"containerInfo\\": \\"987654321098\\"}; consumer project_number:987654321098; '
            "?project=987654321098; /Users/someone/x.py /private/tmp/abc/d /var/folders/xy/T/z")
    out = ledger.scrub(text)
    assert "987654321098" not in out and "/Users/" not in out and "/private/" not in out and "/var/folders" not in out
    keep = "order #W2611340, item 9612497925, $1234.56, user mia_garcia_4516"
    assert ledger.scrub(keep) == keep  # conversation content is left alone


def test_a_failed_gemini_call_never_puts_the_key_in_a_run_file(tmp_path, monkeypatch):
    """LiteLLM sends the Gemini key in the URL, and tau2 saves a failed call's traceback (critique round 4)."""
    import httpx
    from litellm.llms.custom_httpx.http_handler import HTTPHandler
    from tau2.runner.progress import run_with_retry

    fake, project = "FAKEKEY0000test0000", "987654321098"
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)  # the URL pattern alone must catch it
    details = [{"metadata": {"consumer": f"projects/{project}", "containerInfo": project,
                             "activationUrl": f"https://console.developers.google.com/apis?project={project}"}}]

    def gemini_call(code: int, status: str, message: str):
        body = json.dumps({"error": {"code": code, "status": status, "message": message, "details": details}})
        reply = httpx.MockTransport(lambda request: httpx.Response(code, text=body, request=request))
        client = HTTPHandler(client=httpx.Client(transport=reply))
        call = llm_patch.with_backoff(litellm.completion, max_attempts=2, sleep=lambda s: None)
        return lambda: call(model="gemini/gemma-4-31b-it", messages=[{"role": "user", "content": "hi"}],
                            api_key=fake, client=client, num_retries=0)

    # A Google account error stops the run (DEVIATIONS.md, 2026-12-14), so tau2 saves no traceback for it. Its
    # message goes to the ledger note and the attempt log, and it holds neither the key nor the project.
    disabled = gemini_call(403, "PERMISSION_DENIED",
                           f"Generative Language API has not been used in project {project} before or it is disabled.")
    with pytest.raises(llm_patch.QuotaStop) as stopped:
        run_with_retry(disabled, task=SimpleNamespace(id="5"), trial=0, seed=1, max_retries=0, retry_delay=0,
                       console_display=False)
    assert fake not in str(stopped.value) and project not in str(stopped.value)
    llm_patch.QUOTA_STOP.clear()
    llm_patch.STOP_REASON.clear()
    # An error that fails only its conversation: tau2 saves its traceback, with the key in the URL.
    invalid = gemini_call(400, "INVALID_ARGUMENT", f"Request for project {project} contains an invalid argument.")
    sim = run_with_retry(invalid, task=SimpleNamespace(id="5"), trial=0, seed=1, max_retries=0, retry_delay=0,
                         console_display=False)
    assert fake in sim.info["error_traceback"]  # what tau2 saves: the leak this test guards against
    results = tmp_path / "results.json"
    results.write_text(json.dumps({"simulations": [sim.model_dump(mode="json")], "tasks": [], "info": {}}))
    ledger.write_run_outputs("t", results, tmp_path / "out")
    text = gzip.decompress((tmp_path / "out" / "tasks" / "5.json.gz").read_bytes()).decode()
    assert fake not in text and "key=[redacted]" in text
    assert project not in text  # the Google Cloud project number is an account ID too
    ledger.append_infra_log(results, tmp_path / "out")
    assert project not in (tmp_path / "out" / ledger.INFRA_LOG).read_text()


def test_every_failed_attempt_is_logged_with_its_time_and_no_key(tmp_path, monkeypatch):
    from tau2.runner import batch
    from tau2.utils.errors import NonRetryableError

    from gate import runner

    monkeypatch.setenv("GEMINI_API_KEY", "FAKEKEY-for-a-test-0001")
    backup = tmp_path / "backup" / "v1-baseline"
    runner.install_attempt_log(tmp_path, backup)
    outcomes = iter([RuntimeError("503 from https://x.test/m:generateContent?key=FAKEKEY-for-a-test-0001"), None])

    def flaky():
        error = next(outcomes)
        if error:
            raise error
        return SimpleNamespace(trial=None)

    # tau2 retries the conversation inside the run and keeps only the success: the log keeps the failure.
    batch.run_with_retry(flaky, task=SimpleNamespace(id="5"), trial=0, seed=1, max_retries=2, retry_delay=0,
                         console_display=False)
    lines = [json.loads(x) for x in (tmp_path / ledger.ATTEMPTS).read_text().splitlines()]
    assert [(x["event"], x["attempt"]) for x in lines] == [("start", 1), ("fail", 1), ("start", 2)]
    fail = lines[1]
    assert (fail["task_id"], fail["trial"], fail["error_type"], fail["stop"]) == ("5", 0, "RuntimeError", False)
    assert fail["kind"] == "other"  # raised outside a model call
    assert "FAKEKEY" not in fail["error"] and fail["utc"].startswith("20") and fail["invocation"]
    assert (tmp_path / runner.STARTED_MARK).exists() and (backup / runner.STARTED_MARK).exists()

    def quota():
        raise NonRetryableError("daily_cap: test")

    with pytest.raises(NonRetryableError):  # a quota stop is logged too, then stops the run as before
        batch.run_with_retry(quota, task=SimpleNamespace(id="9"), trial=1, seed=1, max_retries=2, retry_delay=0,
                             console_display=False)
    last = json.loads((tmp_path / ledger.ATTEMPTS).read_text().splitlines()[-1])
    assert (last["event"], last["task_id"], last["trial"], last["error_type"]) == ("fail", "9", 1, "NonRetryableError")
    assert last["stop"] is True  # not a failure of the conversation: the 3-day close skips it
    assert last["kind"] == "stop"

    def network():
        raise llm_patch._stop(llm_patch.NetworkStop, "network", "network: test")

    with pytest.raises(llm_patch.NetworkStop):  # a lost network: an interrupt, like a quota stop
        batch.run_with_retry(network, task=SimpleNamespace(id="11"), trial=0, seed=1, max_retries=2,
                             retry_delay=0, console_display=False)
    last = json.loads((tmp_path / ledger.ATTEMPTS).read_text().splitlines()[-1])
    assert (last["task_id"], last["stop"], last["kind"]) == ("11", True, "network")


def test_an_attempt_records_the_kind_of_error_under_tau2_s_own():
    from gate import runner

    inner = llm_patch._tag(RuntimeError("413 too large"), "too_large")
    try:
        try:
            raise inner
        except RuntimeError as e:
            raise ValueError("tau2 wrapped it") from e
    except ValueError as outer:
        assert runner.error_kind(outer) == "too_large"
    assert runner.error_kind(KeyboardInterrupt()) == "interrupt"


def test_every_attempt_names_the_agent_it_ran(tmp_path):
    from tau2.runner import batch

    from gate import runner

    runner.install_attempt_log(tmp_path, None, runner.agent_sha256())
    batch.run_with_retry(lambda: SimpleNamespace(trial=None), task=SimpleNamespace(id="5"), trial=0, seed=1,
                         max_retries=0, retry_delay=0, console_display=False)
    start = json.loads((tmp_path / ledger.ATTEMPTS).read_text().splitlines()[0])
    assert start["agent_sha256"] == runner.agent_sha256()[:12]


def test_the_agent_hash_covers_the_agents_files_and_nothing_else(tmp_path, monkeypatch):
    from gate import runner

    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "__init__.py").write_text("AGENT = 'a'\n")
    monkeypatch.setattr(runner, "AGENT_DIR", tmp_path)
    first = runner.agent_sha256()
    (tmp_path / "__pycache__" / "__init__.cpython-312.pyc").write_bytes(b"cache")
    (tmp_path / ".DS_Store").write_bytes(b"finder")
    assert runner.agent_sha256() == first
    (tmp_path / "rules.txt").write_text("a new rule\n")
    assert runner.agent_sha256() != first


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


def test_the_plans_pace_comes_from_the_public_ledger_and_never_from_a_run_folder(tmp_path, monkeypatch):
    """Until Dec 2026 it read the latest run's conversations.csv, a sealed file since the baseline
    (DEVIATIONS.md, 2026-12-04)."""
    from gate import runner

    spec = load_spec(Path("configs/v1.yaml"))
    a, u = spec.agent.model, spec.user.model
    ledger_csv = tmp_path / "ledger.csv"
    ledger_csv.write_text("run_id,agent_model,user_model,conversations_done,wall_seconds\n"
                          f"old,{a},{u},10,6000\nr,{a},{u},28,100000\nr,{a},{u},30,1200\nother,x,{u},5,99\n")
    monkeypatch.setattr(runner, "LEDGER_PATH", ledger_csv)
    sealed = tmp_path / "runs" / "r"
    sealed.mkdir(parents=True)
    (sealed / "conversations.csv").write_text("task_id,duration_s,infra_error\n1,999999,False\n")
    monkeypatch.setattr(runner, "RUNS_DIR", tmp_path / "runs")
    opened = []
    real_open = Path.open
    monkeypatch.setattr(Path, "open", lambda self, *a, **k: opened.append(self) or real_open(self, *a, **k))
    # The latest matching row finished 2 conversations (30 - 28) in 1,200 seconds: 10 minutes each.
    assert runner.measured_minutes_per_conv(spec) == ("r", 10.0)
    assert opened == [ledger_csv]
