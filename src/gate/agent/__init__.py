"""The agent under test (PREREG.md section 2). Fixes go here and nowhere else.

At the `v1` tag this was tau2's own `llm_agent`, unchanged. v2 is the same agent after one round of
fixes (DEVIATIONS.md, 2026-12-04): five short rules added to its instructions, each logged with the
practice conversations behind it in docs/fix_log.md. The policy it reads is unchanged.

install() registers that agent with tau2's registry and does nothing else. AGENT names it, so the
runner's code stays the same between `v1` and `v2`. This module imports only tau2: a fix that
loaded any other gate module would make a sealed run load code its tag does not freeze, which voids
the run (PREREG.md section 3).

A fix may change the agent's prompt, tool-use instructions or guard rules. It may not change the
tasks, the client policy, the scoring, the models or their settings. No fix may settle an open
question in client/ambiguity_log.md or target a tau2 issue flagged in DEVIATIONS.md, and each one
cites practice conversations only (DEVIATIONS.md, 2026-12-04).
"""

from __future__ import annotations

from tau2.agent.llm_agent import AGENT_INSTRUCTION, SYSTEM_PROMPT, LLMAgent

AGENT = "larkhaven_agent"

# One round of fixes (DEVIATIONS.md, 2026-12-04). Each rule cites practice conversations only:
# see docs/fix_log.md. No database IDs here (tests/test_client_policy.py).
FIXES = """
Also follow these rules:
- Exchanges and item changes: each new item must be a different item of the same product, with a different item ID. If the customer asks for the very same item again, explain that the policy only allows a different option of the same product, and ask which option they would like instead.
- Requests you cannot fulfil: if the policy does not allow a request, or it is outside your actions, tell the customer, and then ask whether they need help with anything else. Do not transfer to a human agent on your own initiative while the customer may still have requests that you can handle.
- Money: say that money has been charged, refunded or credited only if a tool result shows that payment or refund. If no tool result shows it, give the amount without saying that the money has already moved.
- Totals: before you state a total of two or more amounts, compute it with the calculate tool.
- One step at a time: make at most one tool call in a message, and do not write to the customer in a message that makes a tool call.
""".strip()


def instructions() -> str:
    """The agent's instructions: tau2's own, then the fixes. The policy follows them in the prompt."""
    return f"{AGENT_INSTRUCTION}\n\n{FIXES}"


class LarkhavenAgent(LLMAgent):
    """tau2's LLMAgent with the fixed instructions. Everything else is tau2's own."""

    @property
    def system_prompt(self) -> str:
        return SYSTEM_PROMPT.format(domain_policy=self.domain_policy, agent_instruction=instructions())


def create_agent(tools, domain_policy, **kwargs):
    """Factory with the same arguments as tau2's create_llm_agent."""
    return LarkhavenAgent(
        tools=tools,
        domain_policy=domain_policy,
        llm=kwargs.get("llm"),
        llm_args=kwargs.get("llm_args"),
        additional_stop_tool_names=kwargs.get("additional_stop_tool_names", frozenset()),
    )


def install() -> None:
    """Register the fixed agent with tau2's registry, once. Nothing else is registered or patched."""
    from tau2.registry import registry

    if registry.get_agent_factory(AGENT) is None:
        registry.register_agent_factory(create_agent, AGENT)
