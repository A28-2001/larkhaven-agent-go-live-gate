"""Runtime patches to tau2's LLM call path. The pinned tau2 code is never edited.

1. Exponential backoff with jitter on rate limits and transient API errors.
   tau2 passes num_retries to LiteLLM, whose sync retry path waits 0 seconds between
   attempts. We set num_retries=0 in the run args and retry here instead. When the
   provider says how long to wait (Gemini "retryDelay", Groq "try again in"), we wait
   at least that long. A provider that says it is overloaded gets more attempts.
2. Bad-key, no-free-quota and daily-cap errors stop the whole run (tau2 NonRetryableError),
   so a spent quota does not burn through the remaining tasks. So do Google account errors: a key
   or project without permission (403), a model it cannot reach (404), or a location Google does
   not serve (400). They are read from Google's own status in the error, not from its digits
   (DEVIATIONS.md, 2026-12-14). Rerun the same command after the quota resets, or once the account
   is fixed: tau2 skips finished conversations and retries failed ones. A request too large for
   the free limits fails only its own conversation, as an infrastructure error.
3. A lost connection or a timeout that outlasts its retries stops the whole run too, as an
   interrupt (NetworkStop): a sleeping Mac or a dropped network is not a failure of the
   conversation. Every request has an explicit time limit (DEVIATIONS.md, 2026-12-04).
4. Every error that ends a call carries its kind (gate_kind), so the attempt log can record it
   and the rerun check can count only the kinds that come from the conversation's own path.
5. Token usage keeps cached and reasoning tokens and the provider's rate-limit headers.
   tau2's own get_response_usage keeps only prompt and completion tokens.
"""

from __future__ import annotations

import random
import re
import threading
import time
from collections import Counter
from typing import Any, Callable, Optional

STATS: Counter = Counter()
_STATS_LOCK = threading.Lock()
# Set once the run must stop: a key, quota or account error (QuotaStop), or a lost network (NetworkStop).
# Every later call raises the same stop at once.
QUOTA_STOP = threading.Event()
STOP_REASON: dict[str, Any] = {}

# Groq: "tokens per day (TPD)". Gemini: quota IDs such as "GenerateRequestsPerDayPerProjectPerModel-FreeTier".
DAILY_CAP_MARKERS = ("per day", "(tpd)", "(rpd)", "tokens_per_day", "requests_per_day", "daily", "perday")
# Groq: 413 "Request too large". Gemini: "The input token count (N) exceeds the maximum number of tokens allowed".
TOO_LARGE_MARKERS = ("request too large", "request_too_large", "error code: 413", "status_code=413",
                     "exceeds the maximum number of tokens")
# Groq: "Invalid API Key". Gemini: "API key not valid", reason "API_KEY_INVALID".
AUTH_MARKERS = ("invalid api key", "invalid_api_key", "incorrect api key", "authenticationerror",
                "api key not valid", "api_key_invalid")
# Gemini returns "limit: 0" when the project has no free quota for that model at all.
NO_FREE_QUOTA = re.compile(r"limit: 0\b")
# too_large is not here: a request over the free limits can never pass, but it fails only its own
# conversation (tau2 retries it, then records an infrastructure error and goes on). Stopping the whole
# run would replay the same conversation on every resume and never finish (PREREG.md section 4).
STOP_KINDS = ("auth", "no_free_quota", "daily_cap", "account")
# Words that mean the provider is overloaded, in any error: not our own limit, and not a plain 500.
BUSY_MARKERS = ("high demand", "overloaded", "capacity")
# LiteLLM 1.82.6 raises BadRequestError for a Gemini error with the digits "403" anywhere in its text, unless
# an earlier check matches. A 429's wait time can hold them: "Please retry in 18.764474034s" did (v1, task 96).
# Trust Google's own status instead (DEVIATIONS.md, Nov 30, 2026).
GEMINI_429 = re.compile(r'"code":\s*429\b.*"status":\s*"resource_exhausted"', re.DOTALL)
# Google account errors, which would fail every later conversation, so they stop the run like a bad key
# (DEVIATIONS.md, 2026-12-14): the key or project has no permission (403 PERMISSION_DENIED), the model is out of
# its reach (404 NOT_FOUND), or Google does not serve where the run is (400 FAILED_PRECONDITION with "User location
# is not supported for the API use", or "Gemini API free tier is not available in your country"). As with
# GEMINI_429, read from Google's own code and status in the error, and for the 400 one of those two phrases too.
# LiteLLM 1.82.6 raises BadRequestError with status_code 403 for the first, NotFoundError for the second and
# BadRequestError for the third.
GOOGLE_DENIED = re.compile(r'"code":\s*403\b.*"status":\s*"permission_denied"', re.DOTALL)
GOOGLE_NOT_FOUND = re.compile(r'"code":\s*404\b.*"status":\s*"not_found"', re.DOTALL)
GOOGLE_PRECONDITION = re.compile(r'"code":\s*400\b.*"status":\s*"failed_precondition"', re.DOTALL)
LOCATION_MARKERS = ("user location is not supported", "not available in your country")
# Attempts for one call while the provider says it is overloaded, as install() sets it: 14 to 28 minutes of
# waiting. Other retried errors keep with_backoff's 12 (DEVIATIONS.md, Nov 30, 2026).
BUSY_ATTEMPTS = 20
# Seconds a request may take before LiteLLM gives up on it with a Timeout, which is retried like a lost
# connection. 600 is LiteLLM 1.82.6's own default for completion() (main.py, "TIMEOUT LOGIC"), so runs
# behave as the baseline did. It is set here so the limit shows in our code and cannot change with the
# library (DEVIATIONS.md, 2026-12-04).
REQUEST_TIMEOUT_S = 600.0

_RETRY_HINTS = (
    re.compile(r"retrydelay['\"]?\s*:\s*['\"](\d+(?:\.\d+)?)s"),         # Gemini RetryInfo
    re.compile(r"retry in (\d+(?:\.\d+)?)\s*s"),                          # Gemini message text
    re.compile(r"try again in (?:(\d+)m)?(\d+(?:\.\d+)?)s"),              # Groq, e.g. "1m26.4s"
)


def _bump(key: str, n: int = 1) -> None:
    with _STATS_LOCK:
        STATS[key] += n


def _non_retryable_base() -> type[Exception]:
    try:
        from tau2.utils.errors import NonRetryableError

        return NonRetryableError
    except Exception:  # tau2 not importable (unit tests without the submodule)
        return RuntimeError


class QuotaStop(_non_retryable_base()):
    """A limit that retrying cannot fix today, or an account to fix first. Stops the run; resume later."""


class NetworkStop(_non_retryable_base()):
    """A lost connection or a timeout that outlasted its retries. Stops the run as an interrupt: the
    attempt is not a failure of the conversation (DEVIATIONS.md, 2026-12-04). Resume later."""


def _tag(exc: BaseException, kind: str) -> BaseException:
    """Record the error's kind on the exception, for the attempt log (gate.runner.error_kind)."""
    try:
        exc.gate_kind = kind  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001 - an exception that refuses attributes keeps no kind
        pass
    return exc


def _stop(cls: type, kind: str, reason: str) -> BaseException:
    """Stop the run: every later call raises the first stop again."""
    STOP_REASON.setdefault("reason", reason)
    STOP_REASON.setdefault("cls", cls)
    STOP_REASON.setdefault("kind", kind)
    QUOTA_STOP.set()
    return _tag(STOP_REASON["cls"](STOP_REASON["reason"]), STOP_REASON["kind"])


def classify(exc: Exception) -> str:
    """Return the error kind.

    Stops the run: 'auth', 'no_free_quota', 'daily_cap', 'account'.
    'account' is a Google account error, read from Google's own code and status in the error: a 403 with
    PERMISSION_DENIED, a 404 with NOT_FOUND, or a 400 with FAILED_PRECONDITION and "User location is not
    supported" or "not available in your country". It is checked last, so every other kind still wins
    wherever it matches. Only an error that would otherwise be 'fatal' can be 'account' (DEVIATIONS.md,
    2026-12-14).
    Raised at once, failing only that conversation: 'too_large', 'fatal'.
    Retried: 'busy' (the provider is overloaded, e.g. Gemini 503 "high demand"),
    'rate_limited' (our own per-minute limit), 'retryable' (connection errors, timeouts).
    A 'retryable' error that outlasts its retries stops the run as an interrupt (NetworkStop).
    """
    import litellm

    msg = str(exc).lower()
    if isinstance(exc, litellm.AuthenticationError) or any(m in msg for m in AUTH_MARKERS):
        return "auth"
    if NO_FREE_QUOTA.search(msg):
        return "no_free_quota"
    rate_limit = isinstance(exc, litellm.RateLimitError) or (
        isinstance(exc, litellm.BadRequestError) and GEMINI_429.search(msg) is not None
    )
    if rate_limit and any(m in msg for m in DAILY_CAP_MARKERS):
        return "daily_cap"
    if any(m in msg for m in TOO_LARGE_MARKERS):
        return "too_large"
    if isinstance(exc, (litellm.ServiceUnavailableError, litellm.InternalServerError)):
        return "busy"
    if rate_limit:
        return "busy" if any(m in msg for m in BUSY_MARKERS) else "rate_limited"
    if isinstance(exc, (litellm.APIConnectionError, litellm.Timeout)):
        return "retryable"
    if (GOOGLE_DENIED.search(msg) or GOOGLE_NOT_FOUND.search(msg)
            or (GOOGLE_PRECONDITION.search(msg) and any(m in msg for m in LOCATION_MARKERS))):
        return "account"
    return "fatal"


def overloaded(exc: Exception) -> bool:
    """The provider says it is overloaded: a 503, or a message like "high demand".

    LiteLLM raises InternalServerError for Google's 503 "The model is overloaded", so the words count too.
    Narrower than the kind 'busy', which also holds plain 500 errors. A 500 can come back for the same
    request every time, so it keeps the ordinary number of attempts.
    """
    import litellm

    return isinstance(exc, litellm.ServiceUnavailableError) or any(m in str(exc).lower() for m in BUSY_MARKERS)


def retry_hint_seconds(exc: Exception) -> Optional[float]:
    """Seconds the provider asked us to wait, if the error says so."""
    msg = str(exc).lower()
    for pattern in _RETRY_HINTS:
        m = pattern.search(msg)
        if not m:
            continue
        nums = [g for g in m.groups() if g is not None]
        if len(m.groups()) == 2:  # Groq: optional minutes, then seconds
            minutes = float(m.group(1) or 0)
            return minutes * 60 + float(m.group(2))
        return float(nums[0])
    return None


def with_backoff(
    fn: Callable[..., Any],
    max_attempts: int = 12,
    base_seconds: float = 2.0,
    cap_seconds: float = 120.0,
    sleep: Callable[[float], None] = time.sleep,
    busy_attempts: Optional[int] = None,
) -> Callable[..., Any]:
    # Patient by design: on Nov 26, 2026, Gemma 4 on the Gemini free tier answered most calls with
    # 503 "high demand" and needed waits of about a minute. If one call gives up, tau2 restarts the
    # whole conversation, which costs far more than waiting. 12 attempts wait 6 to 12 minutes in all, or
    # longer if the provider asks for it. In v1 that was too short: 10 of 30 conversations restarted because
    # the provider stayed overloaded, and it answered again 1 to 7 minutes later. So overload errors
    # get busy_attempts (max_attempts if not given) and are counted apart: a long overload does not use up
    # the attempts of a per-minute limit that follows it.
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        if QUOTA_STOP.is_set():
            raise _tag(STOP_REASON.get("cls", QuotaStop)(STOP_REASON.get("reason", "quota stop")),
                       STOP_REASON.get("kind", "stop"))
        failed: Counter = Counter()  # this call's failed attempts: overload errors (True) and the rest (False)
        while True:
            try:
                _bump("api_calls")
                return fn(*args, **kwargs)
            except Exception as exc:  # noqa: BLE001
                kind = classify(exc)
                _bump(f"api_error_{kind}")
                if kind in STOP_KINDS:
                    from gate.ledger import scrub  # scrubbed before the cut, so no key is left half cut

                    raise _stop(QuotaStop, kind, f"{kind}: {scrub(str(exc))[:300]}") from exc
                if kind in ("fatal", "too_large"):
                    raise _tag(exc, kind)
                patient = kind == "busy" and overloaded(exc)
                failed[patient] += 1
                if failed[patient] >= (busy_attempts if patient and busy_attempts else max_attempts):
                    if kind == "retryable":
                        from gate.ledger import scrub

                        raise _stop(NetworkStop, "network", f"network: {scrub(str(exc))[:300]}") from exc
                    raise _tag(exc, kind)
                wait = min(cap_seconds, base_seconds * 2 ** (failed[patient] - 1)) * random.uniform(0.5, 1.0)
                hint = retry_hint_seconds(exc)
                if hint is not None:
                    wait = min(cap_seconds, max(wait, hint + 1.0))
                _bump("api_retries")
                sleep(wait)

    return wrapped


def with_timeout(fn: Callable[..., Any], seconds: float = REQUEST_TIMEOUT_S) -> Callable[..., Any]:
    """Give every request an explicit time limit, unless the caller set one."""
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        kwargs.setdefault("timeout", seconds)
        return fn(*args, **kwargs)

    return wrapped


def usage_with_cache(response: Any) -> dict | None:
    """Replacement for tau2.utils.llm_utils.get_response_usage."""
    usage = response.get("usage") if hasattr(response, "get") else getattr(response, "usage", None)
    if usage is None:
        return None
    out: dict[str, Any] = {
        "completion_tokens": usage.completion_tokens,
        "prompt_tokens": usage.prompt_tokens,
    }
    ptd = getattr(usage, "prompt_tokens_details", None)
    out["cached_tokens"] = (getattr(ptd, "cached_tokens", None) or 0) if ptd else 0
    ctd = getattr(usage, "completion_tokens_details", None)
    out["reasoning_tokens"] = (getattr(ctd, "reasoning_tokens", None) or 0) if ctd else 0
    hidden = getattr(response, "_hidden_params", None) or {}
    headers = hidden.get("additional_headers") or {}
    ratelimit = {k: v for k, v in headers.items() if "ratelimit" in str(k).lower()}
    if ratelimit:
        out["ratelimit"] = ratelimit
    return out


_INSTALLED = False


def install() -> None:
    """Patch tau2's LLM module in place. Safe to call more than once."""
    global _INSTALLED
    if _INSTALLED:
        return
    import tau2.utils.llm_utils as llm_utils

    llm_utils.completion = with_backoff(with_timeout(llm_utils.completion), busy_attempts=BUSY_ATTEMPTS)
    llm_utils.get_response_usage = usage_with_cache
    _INSTALLED = True
