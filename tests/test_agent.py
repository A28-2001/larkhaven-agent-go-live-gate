"""The fixed agent in src/gate/agent/ (DEVIATIONS.md, 2026-12-04; docs/fix_log.md)."""

import json
import subprocess
import sys
from pathlib import Path

import tiktoken
import yaml

from gate import agent, policy_patch
from gate.models import REPO_ROOT

# Gemma's free tier refuses any request over 16,000 tokens a minute, and the largest v1 request was
# 12,613. The round of fixes may add at most this many Gemma tokens to the prompt (phase 3 critique, m4).
MAX_ADDED_GEMMA_TOKENS = 1_500


def test_install_adds_only_the_agent_and_loads_no_unfrozen_gate_code():
    """A sealed run that loads gate code outside RUN_FILES is void (PREREG.md section 3), and nothing
    else limits what install() may patch. Checked in a fresh interpreter, so no other test hides an import."""
    code = r"""
import json, sys
from tau2.registry import registry

def snapshot():
    return {k: dict(v) for k, v in vars(registry).items() if isinstance(v, dict)}

before = snapshot()
from gate import agent
agent.install()
agent.install()
after = snapshot()
loaded = [m for name, m in list(sys.modules.items()) if name == "gate" or name.startswith("gate.")]
from gate.runner import unfrozen_gate_modules
changed = {k: sorted(set(after[k]) ^ set(before[k])) for k in after if after[k] != before[k]}
print(json.dumps({"changed": changed, "unfrozen": unfrozen_gate_modules(loaded),
                  "loaded": sorted(m.__name__ for m in loaded)}))
"""
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, check=True)
    result = json.loads(out.stdout.strip().splitlines()[-1])
    assert result["changed"] == {"_agent_factories": [agent.AGENT]}
    assert result["unfrozen"] == []
    assert result["loaded"] == ["gate", "gate.agent"]


def test_the_fixes_add_at_most_1500_gemma_tokens():
    from tau2.agent.llm_agent import AGENT_INSTRUCTION

    limits = yaml.safe_load((REPO_ROOT / "configs" / "free_models.yaml").read_text())["models"]
    ratio = limits["gemini/gemma-4-31b-it"]["tokenizer_ratio"]
    enc = tiktoken.get_encoding("o200k_base")
    added = len(enc.encode(agent.instructions())) - len(enc.encode(AGENT_INSTRUCTION))
    assert 0 < added * ratio <= MAX_ADDED_GEMMA_TOKENS


def test_the_built_agent_reads_the_policy_after_the_fixed_instructions():
    from tau2.runner.build import build_text_orchestrator

    from gate.runner import build_tau2_config, load_spec, resolve_tasks

    config = build_tau2_config(load_spec(Path("configs/v1.yaml")))
    assert config.agent == agent.AGENT
    policy = (REPO_ROOT / "client" / "policy.md").read_text()
    policy_patch.install(policy)
    built = build_text_orchestrator(config, resolve_tasks(config)[0]).agent
    assert isinstance(built, agent.LarkhavenAgent)
    # The runner's policy check needs the policy itself unchanged (gate.runner.preflight_policy).
    assert built.domain_policy.startswith(policy)
    prompt = built.system_prompt
    assert agent.instructions() in prompt and policy in prompt
    assert prompt.index(agent.FIXES) < prompt.index(policy)


def test_the_fixes_name_no_tool_the_agent_does_not_have():
    """Fix 4 names the calculate tool. A rule naming a tool the agent lacks would send it looking."""
    from tau2.runner.build import build_text_orchestrator

    from gate.runner import build_tau2_config, load_spec, resolve_tasks

    config = build_tau2_config(load_spec(Path("configs/v1.yaml")))
    policy_patch.install((REPO_ROOT / "client" / "policy.md").read_text())
    built = build_text_orchestrator(config, resolve_tasks(config)[0]).agent
    names = {t.name for t in built.tools}
    assert "calculate" in names
    assert "calculate tool" in agent.FIXES


def test_the_fix_check_reruns_v1_with_the_same_settings():
    """Only the agent differs between v1 and the fix check (SPEC.md section 9; seed 300 by Aakash, Dec 4)."""
    from gate.runner import load_spec

    v1, fix = load_spec(Path("configs/v1.yaml")), load_spec(Path("configs/fix-check.yaml"))
    assert fix.run_id == "fix-check"
    assert fix.model_dump(exclude={"run_id", "purpose"}) == v1.model_dump(exclude={"run_id", "purpose"})
    assert fix.seed == 300 and len(fix.task_ids) == 30


def test_the_label_queue_and_the_checker_know_the_fix_check_by_its_exact_name():
    from gate import labels, said_vs_did
    from gate.runner import LABELED_RUNS, load_spec

    assert labels.FIX_CHECK_RUN == load_spec(Path("configs/fix-check.yaml")).run_id
    assert labels.fix_check_tasks() == sorted(load_spec(Path("configs/fix-check.yaml")).task_ids, key=int)
    assert said_vs_did.LABELED_RUNS == LABELED_RUNS == (*labels.QUEUE_RUNS, labels.FIX_CHECK_RUN)
