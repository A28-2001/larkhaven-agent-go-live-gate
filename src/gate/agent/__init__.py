"""The agent under test (PREREG.md section 2). Fixes go here and nowhere else.

At the `v1` tag this is tau2's own `llm_agent`, unchanged: AGENT names it, and install() adds
nothing. A fix registers its own agent with tau2 in install() and names it in AGENT, so the
runner's code stays the same between `v1` and `v2`.

A fix may change the agent's prompt, tool-use instructions or guard rules. It may not change
the tasks, the client policy, the scoring, the models or their settings. Each fix is logged with
the practice conversations that motivated it.
"""

AGENT = "llm_agent"


def install() -> None:
    """Register the fixed agent with tau2's registry. v1 has no fix, so nothing is registered."""
