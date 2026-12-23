"""The phase 4 docs that critique 7 asked to bring up to date (#PL3, #PL5, #OC5, #CL10, #CL5, #M1). No gate code
reads their words, so these tests hold them: the simulator audit's place before `v2`, the README's "Where it stands",
the launch checklist, the rules page's calls, and the view edits after kappa."""

import re

from gate.models import REPO_ROOT

ORDER = (REPO_ROOT / "docs" / "phase4_order.md").read_text()
README = (REPO_ROOT / "README.md").read_text()
CHECKLIST_PATH = REPO_ROOT / "docs" / "launch_checklist.md"
RULES = (REPO_ROOT / "docs" / "checker_rules.md").read_text()


def _step(n: int) -> str:
    """Step n of the phase 4 order, up to the next step."""
    found = re.search(rf"^{n}\. \*\*.*?(?=^{n + 1}\. \*\*|\Z)", ORDER, re.M | re.S)
    assert found, n
    return found.group(0)


def test_step_8_puts_the_simulator_audit_after_any_change_to_the_tagging_rules():
    step = _step(8)
    bullets = [line for line in step.splitlines() if line.startswith("   - ")]
    audit = [i for i, line in enumerate(bullets) if "simulator audit" in line]
    owed = [i for i, line in enumerate(bullets) if line.startswith("   - Every rule Aakash still owes")]
    assert len(audit) == 1 and len(owed) == 1 and audit[0] > owed[0]
    line = bullets[audit[0]]
    assert "PREREG.md section 8" in line and "`gate.sim_audit`" in line
    assert "after any change to the tagging rules" in line and "(critique 7, #PL3)" in line
    assert "no `v2` before step 8 is done" in ORDER  # so the audit is done before v2


def test_step_9_sends_the_launch_through_the_checklist():
    assert "Before the launch, go through `docs/launch_checklist.md` (critique 7, #PL5)." in _step(9)
    assert CHECKLIST_PATH.exists()


def test_where_it_stands_says_kappa_is_done():
    stands = README.split("**Where it stands:**", 1)[1].split("\n## ", 1)[0]
    done, now, nxt = (re.search(rf"^- \*\*{w}:\*\* .*$", stands, re.M).group(0) for w in ("Done", "Now", "Next"))
    assert "kappa" in done and "Dec 9" in done and "judge's agreement" in done
    assert "kappa" not in now and "agreement" not in now
    assert "end-of-phase-4 critique" in now and "simulator audit" in now
    assert "kappa" not in nxt and "`v2` tag" in nxt


def test_the_launch_checklist_holds_each_line_of_critique_7_item_9():
    text = CHECKLIST_PATH.read_text()
    items = [line for line in text.splitlines() if line.startswith("- [ ] ")]
    assert len(items) == 8
    want = {
        "the free limits, with the date they were last checked": ("free limits", "`docs/limits.md`, line 3",
                                                                  "`configs/free_models.yaml`"),
        "two practice chats first": ("two practice chats", "two practice tasks", '"a 2-task dry run', "SPEC.md",
                                     "section 8.1", "`configs/final.yaml`"),
        "the canary before": ("`uv run python -m gate.canary`", "**Open:**", "#OC4"),
        "more than 53 hours": ("53 hours", "80 chats", "40 minutes"),
        "the Mac kept awake": ("33.5 hours", "`DEVIATIONS.md`", "caffeinate -i", "lid open"),
        "the thinking after each start": ("thinking after each start", "**Open:**", "#OC1"),
        "a quota stop": ("quota stop", "midnight Pacific", "08:00 UTC", "`docs/limits.md`, last line"),
        "the canary after": ("`uv run python -m gate.canary --compare`", "**Open**", "#OC4"),
    }
    for (name, words), item in zip(want.items(), items):
        for word in words:
            assert word in item, (name, word)


def test_the_checklist_points_at_what_is_there():
    text = CHECKLIST_PATH.read_text()
    limits = (REPO_ROOT / "docs" / "limits.md").read_text().splitlines()
    checked = re.match(r"Checked (\w+ \d+, \d{4})\.", limits[2])
    assert checked and f"last checked on {checked.group(1)} (`docs/limits.md`, line 3)" in text
    assert "midnight Pacific" in limits[-1]
    assert "33.5 hours" in (REPO_ROOT / "DEVIATIONS.md").read_text()
    assert "- A 2-task dry run before every long launch." in (REPO_ROOT / "SPEC.md").read_text()
    for rel in re.findall(r"`((?:docs|configs)/[\w./-]+)`", text):
        assert (REPO_ROOT / rel).exists(), rel
    for module in re.findall(r"`(?:uv run python -m )?gate\.(\w+)", text):
        assert (REPO_ROOT / "src" / "gate" / f"{module}.py").exists(), module


def test_the_new_words_are_plain():
    for text in (CHECKLIST_PATH.read_text(), _step(5), _step(6), _step(8), _step(9),
                 README.split("**Where it stands:**", 1)[1], RULES):
        assert "\u2014" not in text and "\u2013" not in text
        # Name Aakash, or say "you". A quoted chat line, such as the rules page's "OK, she agrees.", is left alone.
        assert not re.search(r"\b(he|his|him|she|her|hers)\b", re.sub(r'"[^"\n]*"', '""', text), re.I)


def test_the_rules_page_says_its_calls_were_shown_before_kappa():
    """Critique 7, #CL5: the page asked for a yes or no on each call before kappa, and none was given. It now says
    the calls were shown on Dec 8 and stand, and that a call Aakash disagrees with later goes in the memo. The table
    stays as it was, its "Your question" column included."""
    lines = RULES.splitlines()
    heading = lines.index("## Calls shown before kappa")
    assert lines[heading + 2] == (
        "Each is a judgment where PREREG.md is silent. They were shown to Aakash on Dec 8, before kappa, and not "
        "answered, so each call stands as the checker makes it. The checker can't change after kappa, so a call "
        "Aakash disagrees with later goes in the memo (critique 7, #CL5).")
    assert lines[heading + 4] == "| Call | What the checker does | Your question |"
    assert "So the calls below were shown to Aakash before kappa, not before `v2` (critique 4, #R7)." in RULES
    for old in ("Calls that need your yes or no", 'A "no" means a change before kappa.', "reads the calls below"):
        assert old not in RULES, old
    item_18 = next(line for line in lines if line.startswith("18. "))
    assert "for Aakash's second look" in RULES
    assert "gets Aakash's second look" in item_18 and "keeps Aakash's label for it" in item_18


def test_steps_5_and_6_name_aakash_and_the_view_edits_after_kappa():
    """Critique 7, #M1: two view edits came after kappa. Step 6 now ends by naming them and saying why kappa did
    not move."""
    assert "until Aakash has labeled positions 16 to 50" in _step(5)
    assert _step(6).rstrip().endswith(
        "Two view edits came after kappa: the Dec 14 crash fix and the card's kind and last four (critique 7, #M1). "
        "The checker's verdicts never use the view, so kappa did not move.")
