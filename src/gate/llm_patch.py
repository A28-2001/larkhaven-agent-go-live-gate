"""Runtime patches to tau2's LLM call path. The pinned tau2 code is never edited.

1. Exponential backoff with jitter on rate limits and transient API errors.
   tau2 passes num_retries to LiteLLM, whose sync retry path waits 0 seconds between
   attempts. We set num_retries=0 in the run args and retry here instead.
2. Bad-key, daily-cap and request-too-large errors stop the whole run (tau2 NonRetryableError),
   so a spent quota does not burn through the remaining tasks. Rerun the same command
   after the quota resets: tau2 skips finished conversations and retries failed ones.
3. Token usage keeps cached and reasoning tokens and the provider's rate-limit headers.
   tau2's own get_response_usage keeps only prompt and completion tokens.
"""

from __future__ import annotations

import random
import threading
import time
from collections import Counter
from typing import Any, Callable

STATS: Counter = Counter()
_STATS_LOCK = threading.Lock()
QUOTA_STOP = threading.Event()
STOP_REASON: dict[str, str] = {}

DAILY_CAP_MARKERS = ("per day", "(tpd)", "(rpd)", "tokens_per_day", "requests_per_day", "daily")
TOO_LARGE_MARKERS = ("request too large", "request_too_large", "error code: 413", "status_code=413")
AUTH_MARKERS = ("invalid api key", "invalid_api_key", "incorrect api key", "authenticationerror")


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
    """Return 'auth', 'daily_cap', 'too_large', 'retryable' or 'fatal'."""
    import litellm

    msg = str(exc).lower()
    if isinstance(exc, litellm.AuthenticationError) or any(m in msg for m in AUTH_MARKERS):
        return "auth"
    if isinstance(exc, litellm.RateLimitError) and any(m in msg for m in DAILY_CAP_MARKERS):
        return "daily_cap"
    if any(m in msg for m in TOO_LARGE_MARKERS):
        return "too_large"
    retryable = (
        litellm.RateLimitError,
        litellm.ServiceUnavailableError,
        litellm.APIConnectionError,
        litellm.Timeout,
        litellm.InternalServerError,
    )
    if isinstance(exc, retryable):
        return "retryable"
    return "fatal"


def with_backoff(
    fn: Callable[..., Any],
    max_attempts: int = 8,
    base_seconds: float = 2.0,
    cap_seconds: float = 90.0,
    sleep: Callable[[float], None] = time.sleep,
) -> Callable[..., Any]:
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
                if kind in ("auth", "daily_cap", "too_large"):
                    STOP_REASON.setdefault("reason", f"{kind}: {str(exc)[:300]}")
                    QUOTA_STOP.set()
                    raise QuotaStop(STOP_REASON["reason"]) from exc
                if kind == "fatal":
                    raise
                last = exc
                if attempt < max_attempts - 1:
                    wait = min(cap_seconds, base_seconds * 2**attempt) * random.uniform(0.5, 1.0)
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
