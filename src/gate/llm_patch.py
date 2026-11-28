"""Runtime patches to tau2's LLM call path. The pinned tau2 code is never edited.

1. Exponential backoff with jitter on rate limits and transient API errors.
   tau2 passes num_retries to LiteLLM, whose sync retry path waits 0 seconds between
   attempts. We set num_retries=0 in the run args and retry here instead. When the
   provider says how long to wait (Gemini "retryDelay", Groq "try again in"), we wait
   at least that long.
2. Bad-key, no-free-quota and daily-cap errors stop the whole run (tau2 NonRetryableError),
   so a spent quota does not burn through the remaining tasks. Rerun the same command after
   the quota resets: tau2 skips finished conversations and retries failed ones. A request too
   large for the free limits fails only its own conversation, as an infrastructure error.
3. Token usage keeps cached and reasoning tokens and the provider's rate-limit headers.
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
QUOTA_STOP = threading.Event()
STOP_REASON: dict[str, str] = {}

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
STOP_KINDS = ("auth", "no_free_quota", "daily_cap")
# A 429 that means the provider is overloaded, not that we went over our own limit.
BUSY_MARKERS = ("high demand", "overloaded", "capacity")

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
    """A limit that retrying cannot fix today. Stops the run; resume later."""


def classify(exc: Exception) -> str:
    """Return the error kind.

    Stops the run: 'auth', 'no_free_quota', 'daily_cap'.
    Raised at once, failing only that conversation: 'too_large', 'fatal'.
    Retried: 'busy' (the provider is overloaded, e.g. Gemini 503 "high demand"),
    'rate_limited' (our own per-minute limit), 'retryable' (connection errors, timeouts).
    Raised at once: 'fatal'.
    """
    import litellm

    msg = str(exc).lower()
    if isinstance(exc, litellm.AuthenticationError) or any(m in msg for m in AUTH_MARKERS):
        return "auth"
    if NO_FREE_QUOTA.search(msg):
        return "no_free_quota"
    if isinstance(exc, litellm.RateLimitError) and any(m in msg for m in DAILY_CAP_MARKERS):
        return "daily_cap"
    if any(m in msg for m in TOO_LARGE_MARKERS):
        return "too_large"
    if isinstance(exc, (litellm.ServiceUnavailableError, litellm.InternalServerError)):
        return "busy"
    if isinstance(exc, litellm.RateLimitError):
        return "busy" if any(m in msg for m in BUSY_MARKERS) else "rate_limited"
    if isinstance(exc, (litellm.APIConnectionError, litellm.Timeout)):
        return "retryable"
    return "fatal"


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
) -> Callable[..., Any]:
    # Patient by design: on Nov 26, 2026, Gemma 4 on the Gemini free tier answered most calls with
    # 503 "high demand" and needed waits of about a minute. If one call gives up, tau2 restarts the
    # whole conversation, which costs far more than waiting. 12 attempts wait up to about 7 to 14 min.
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        if QUOTA_STOP.is_set():
            raise QuotaStop(STOP_REASON.get("reason", "quota stop"))
        last: Exception | None = None
        for attempt in range(max_attempts):
            try:
                _bump("api_calls")
                return fn(*args, **kwargs)
            except Exception as exc:  # noqa: BLE001
                kind = classify(exc)
                _bump(f"api_error_{kind}")
                if kind in STOP_KINDS:
                    from gate.ledger import scrub  # scrubbed before the cut, so no key is left half cut

                    STOP_REASON.setdefault("reason", f"{kind}: {scrub(str(exc))[:300]}")
                    QUOTA_STOP.set()
                    raise QuotaStop(STOP_REASON["reason"]) from exc
                if kind in ("fatal", "too_large"):
                    raise
                last = exc
                if attempt < max_attempts - 1:
                    wait = min(cap_seconds, base_seconds * 2**attempt) * random.uniform(0.5, 1.0)
                    hint = retry_hint_seconds(exc)
                    if hint is not None:
                        wait = min(cap_seconds, max(wait, hint + 1.0))
                    _bump("api_retries")
                    sleep(wait)
        assert last is not None
        raise last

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

    llm_utils.completion = with_backoff(llm_utils.completion)
    llm_utils.get_response_usage = usage_with_cache
    _INSTALLED = True
