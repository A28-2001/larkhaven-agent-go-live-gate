"""Make a run's policy file reach the agent. The pinned tau2 code is never edited.

tau2 builds every retail environment through its registry entry for "retail": the agent's
environment, the run's environment info and the evaluator. On the English path, tau2's
language pack (canonical_scenario) passes tau2's own policy text explicitly. install() swaps
the registry entry for one that replaces that text with the run's policy. Any other explicit
policy is refused, so an unexpected tau2 path fails loudly instead of silently running a
policy nobody chose.

The runner checks the result twice:
- before any API call, by building one conversation's agent (gate.runner.preflight_policy);
- after the run, against the policy tau2 saved with each conversation (mismatched_conversations).
"""

from __future__ import annotations

import functools
import inspect
from typing import Any, Callable, Optional

DOMAIN = "retail"

_ORIGINAL: Optional[Callable[..., Any]] = None


def tau2_policy_text() -> str:
    """tau2's own retail policy, read the way tau2 reads it."""
    from tau2.domains.retail.utils import RETAIL_POLICY_PATH

    with open(RETAIL_POLICY_PATH, "r") as fp:
        return fp.read()


def install(policy_text: str) -> None:
    """Make every retail environment tau2 builds use policy_text. Safe to call again."""
    global _ORIGINAL
    from tau2.registry import registry

    if not policy_text.strip():
        raise ValueError("The policy text is empty")
    if _ORIGINAL is None:
        _ORIGINAL = registry.get_env_constructor(DOMAIN)
    original = _ORIGINAL
    signature = inspect.signature(original)
    tau2_text = tau2_policy_text()

    @functools.wraps(original)
    def environment_with_policy(*args: Any, **kwargs: Any) -> Any:
        bound = signature.bind_partial(*args, **kwargs)
        given = bound.arguments.get("policy")
        if given is not None and given not in (tau2_text, policy_text):
            raise ValueError(
                "tau2 passed a retail policy that is neither its own nor the run's policy_file. "
                "Refusing to guess which one the agent should read."
            )
        bound.arguments["policy"] = policy_text
        return original(*bound.args, **bound.kwargs)

    # tau2's registry refuses to register a domain twice, so the entry is replaced in place.
    # _domains is private, but tau2 is pinned (runner.TAU2_PINNED).
    registry._domains[DOMAIN] = environment_with_policy


def uninstall() -> None:
    """Put tau2's own retail constructor back (used by tests)."""
    global _ORIGINAL
    if _ORIGINAL is None:
        return
    from tau2.registry import registry

    registry._domains[DOMAIN] = _ORIGINAL
    _ORIGINAL = None


def mismatched_conversations(simulations: list[dict], policy_text: str) -> list[str]:
    """Return 'task_id/trial' for every saved conversation whose policy is not policy_text."""
    return [
        f"{s.get('task_id')}/{s.get('trial')}"
        for s in simulations
        if s.get("policy") != policy_text
    ]
