"""The label pages' code in tools/label_pages: the blind guard, the exports and the imports (critique 3, D9 and D10).

Only the v1 practice run and made-up page documents are used: no labeled run and no real label file is read.
"""

import hashlib
import importlib.util
import json
import re
import shutil
import subprocess
import sys

import pytest

from gate import final_labels, labels, personas, sealed_guard, sim_audit, transcript
from gate.models import REPO_ROOT

TOOLS = REPO_ROOT / "tools" / "label_pages"
sys.path.insert(0, str(TOOLS))

import blind_guard  # noqa: E402
import page_docs  # noqa: E402


def _script(rel, name):
    spec = importlib.util.spec_from_file_location(name, TOOLS / rel)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


audit_export = _script("sim_audit/export.py", "sim_audit_page_export")
audit_import = _script("sim_audit/import_tags.py", "sim_audit_page_import")
desk_export = _script("label_desk/export.py", "label_desk_page_export")
desk_import = _script("label_desk/import_answers.py", "label_desk_page_import")


def _sha(text):
    return hashlib.sha256(text.encode()).hexdigest()[:12]


# ---- the guard ----

HIDDEN = [*labels.LABELED_RUNS, "v1-baseline", "data/runs/final/tasks", '"final"', *personas.STYLES,
          *personas.load_personas().values(), "priya_patil", "mamadou_diallo", *blind_guard.WHOLE_WORDS,
          "reward_info"]


SCORE = (*blind_guard.SCORE_WORDS, "reward_info")


@pytest.mark.parametrize("word", HIDDEN, ids=[w[:24] for w in HIDDEN])
def test_the_guard_refuses_what_a_blind_view_hides(word):
    with pytest.raises(SystemExit, match="Refusing"):
        blind_guard.check(f"The agent wrote {word} here.")  # a text, such as a page's code, holds none of them
    data = ([{"run": "final"}] if word == '"final"'  # in page data a quoted "final" in a message is English
            else [{"chat": [{"t": "First line."}], word: 1.0}] if word in blind_guard.EVERYDAY_SCORE_WORDS  # (D8)
            else [{"chat": [{"t": f"First line.\n{word} here."}]}])  # in page data, at the start of a line
    with pytest.raises(SystemExit, match="Refusing"):
        blind_guard.check(data)


@pytest.mark.parametrize("word", SCORE)
def test_the_guard_lets_a_customer_say_reward_and_no_other_score_word(word):
    """Critique 7, #D8: the word "reward" anywhere in a chat stopped the export. In page data that one word now
    counts only as a field name: a key at any depth, or a quoted name before a colon inside a string. The main
    session's check of b20: every other score word, and "reward" with an "_..." ending, is refused anywhere, as
    before #D8."""
    assert blind_guard.EVERYDAY_SCORE_WORDS == ("reward",)
    for said in ([{"chat": [{"n": 1, "k": "customer", "t": f"Do I get {word} points?\n{word}: none yet."}]}],
                 {"rules": f"The {word} of a chat is never shown."}):
        if word == "reward":
            blind_guard.check(said)
        else:
            with pytest.raises(SystemExit, match="Refusing"):
                blind_guard.check(said)
    for bad in ([{"chat": [], word: 1}], {"meta": [{"deep": {word: True}}]},
                [{"chat": [{"k": "result", "t": f'{{"{word}": 1.0}}'}]}],
                [{"chat": [{"k": "result", "t": f"{{'{word}' : 1.0}}"}]}]):
        with pytest.raises(SystemExit, match="Refusing"):
            blind_guard.check(bad)


def test_the_guard_lets_everyday_words_through():
    blind_guard.check("Your final total is $10, the final sale. Is this personal information? It was rewarding.")
    blind_guard.check({"t": 'Is it a "final" sale?\nIt was rewarding.'})  # a quoted word in a message
    with pytest.raises(SystemExit, match="'v1'"):
        blind_guard.check("from run v1", runs=("v1",))


def test_the_guard_finds_a_text_whose_quotes_and_line_breaks_json_escapes(monkeypatch):
    text = 'You answer in "short" bursts.\nYou give your zip code last.'
    monkeypatch.setattr(personas, "load_personas", lambda: {"made_up": text})
    with pytest.raises(SystemExit, match="You answer in"):
        blind_guard.check({"policy": f"Policy. {text} More policy."})
    blind_guard.check({"policy": "Policy. You answer in short bursts."})  # a few of its words are not the text


def test_tau2_persona_names_come_from_its_pack(tmp_path):
    assert {"priya_patil", "mamadou_diallo"} <= set(blind_guard.tau2_persona_names())
    with pytest.raises(SystemExit, match="could not be read"):
        blind_guard.tau2_persona_names(tmp_path / "missing.yaml")


def test_page_data_is_written_outside_the_repo(tmp_path):
    with pytest.raises(SystemExit, match="outside the repo"):
        blind_guard.outside_repo(REPO_ROOT / "data" / "page")
    assert blind_guard.outside_repo(tmp_path) == tmp_path.resolve()


@pytest.mark.parametrize("page", ["label_desk", "sim_audit"])
def test_a_page_holds_code_only_and_fetches_its_data(page):
    html = (TOOLS / page / "index.html").read_text()
    blind_guard.check(html)
    assert re.findall(r'fetch\("([^"]+)"\)', html) == ["meta.json", "views.json"]


@pytest.mark.parametrize("page", ["final", "sim_audit"])
def test_a_hidden_sheet_stays_hidden_on_both_pages(page):
    """The rules sheet is `display: grid` and starts hidden. Without this rule, that display beats the `hidden`
    attribute: the sheet covers the page at load, and Close does not hide it. The audit page had no such rule
    before b33, as the main session found in a browser. The final page had it already."""
    html = (TOOLS / page / "index.html").read_text()
    style = html[html.index("<style>"):html.index("</style>")]
    assert "\n  [hidden] { display: none !important; }\n" in style
    assert ".sheet { position: fixed; inset: 0;" in style and "display: grid; place-items: center;" in style
    assert '<div class="sheet" id="rulesSheet" hidden role="dialog"' in html


def test_the_audit_page_tags_nothing_before_the_saved_tags_load():
    """Critique 7, D5: after a slow load the audit page could show a place with no tags, and one tap on "No sign"
    erased its saved tags. It now has the final page's load gate: nothing is tagged or saved before the first
    snapshot the store confirms, and what was drawn before it is dropped. The browser check in b20's report ran it."""
    html = (TOOLS / "sim_audit" / "index.html").read_text()
    final = (TOOLS / "final" / "index.html").read_text()
    gate = 'if (S.dbState !== "ready" && !(snap.metadata && snap.metadata.fromCache)) {'
    assert gate in html and gate in final and html.count('S.dbState = "ready"') == 1
    after = html[html.index(gate):][:400]
    assert "S.drafts = {};  // nothing could be changed before this: start from what is saved" in after
    assert 'const off = () => S.dbState !== "ready";' in html
    assert "if (!S.db || off()) { renderSave(); return; }" in html
    assert '$("noneBtn").disabled = off(); $("addBtn").disabled = off();' in html
    assert "if (off()) return;  // nothing changes before the saved tags load" in html
    for field in ('aria-pressed="${t.sign === s.key}"${dis}>', 'data-field="message"${dis}>', 'data-remove="${k}"${dis}>',
                  'data-field="rulepick"${dis}>', 'data-field="instruction"${dis}>', 'message"${dis}>${esc(t.quote)}'):
        assert field in html, field
    for state in ('"connecting"', '"slow"', '"error"', '"missing"'):
        assert f"S.dbState === {state}" in html[html.index("function renderSave()"):html.index("function renderTags()")]


def test_the_audit_page_asks_before_it_drops_a_tag_and_starts_the_quote_empty():
    """D9, checked in a browser on made-up data; these lines keep the fix from slipping back."""
    html = (TOOLS / "sim_audit" / "index.html").read_text()
    assert "t.quote = msg.t" not in html
    assert 'askFirst(item, { kind: "none" })' in html and 'askFirst(item, { kind: "remove", k })' in html


# ---- the audit page's own quote check (pick 3A) ----

NODE = shutil.which("node")
BLUE = '"blue"'


def _norm_line(page):
    lines = [line for line in (TOOLS / page / "index.html").read_text().splitlines() if line.startswith("  const norm = ")]
    assert len(lines) == 1, page
    return lines[0]


def test_the_audit_page_folds_quotes_with_the_final_pages_line():
    """b18: the two pages make curly quotes straight with the same line, as the gate's _norm does."""
    assert _norm_line("sim_audit") == _norm_line("final")
    assert "\\u2018\\u2019" in _norm_line("sim_audit") and "\\u201c\\u201d" in _norm_line("sim_audit")


@pytest.mark.skipif(NODE is None, reason="runs the page's own quote check in node")
def test_the_audit_page_matches_curly_quotes_as_its_import_does(tmp_path):
    """Pick 3A: a quote or an instruction typed with curly quotes, as a phone types them, matches the straight words
    on the audit page as in its import (gate.final_labels._check_tags), and a wrong word still does not. The page's
    own norm and tag check run in node as they are, on a made-up conversation."""
    html = (TOOLS / "sim_audit" / "index.html").read_text()
    start = html.index("  // ---- what counts as done ----")
    check = _norm_line("sim_audit") + "\n" + html[start:html.index("  const hasContent", start)]
    said = f"Please cancel it. I don't need the {BLUE} one anymore."
    task = {"id": "made-up", "user_scenario": {"instructions": {"task_instructions": "Don't give your email."}}}
    sim = {"messages": [{"role": "assistant", "content": "Hi! How can I help?"}, {"role": "user", "content": said}]}
    item = {"chat": [{"n": 1, "k": "customer", "t": said}],
            "instructions": [i[2:] if i.startswith("- ") else i for i in transcript.instructions(task)]}
    cases = {
        "straight": (f"I don't need the {BLUE} one", "Don't give your email"),
        "a curly apostrophe": ("I don\u2019t need", "Don\u2019t give your email"),
        "an opening curly quote": ("I don\u2018t need", "Don't give your email"),
        "curly double quotes": ("the \u201cblue\u201d one", "Don't give your email"),
        "a wrong word in the quote": ("I don\u2019t want", "Don't give your email"),
        "a wrong word in the instruction": ("I don't need", "Don\u2019t give your name"),
    }
    (tmp_path / "check.js").write_text(check + """
const input = JSON.parse(require("fs").readFileSync(process.argv[2], "utf8"));
const out = {};
for (const [k, [quote, instruction]] of Object.entries(input.cases))
  out[k] = tagProblem(input.item, { sign: "gives_up", message: 1, quote, instruction });
console.log(JSON.stringify(out));
""")
    (tmp_path / "in.json").write_text(json.dumps({"item": item, "cases": cases}))
    done = subprocess.run([NODE, str(tmp_path / "check.js"), str(tmp_path / "in.json")], capture_output=True,
                          text=True, timeout=60)
    assert done.returncode == 0, done.stderr[-2000:]
    page = json.loads(done.stdout)
    for k in ("straight", "a curly apostrophe", "an opening curly quote", "curly double quotes"):
        assert page[k] == "", k
    assert page["a wrong word in the quote"] == "The quote must be words from message 1."
    assert page["a wrong word in the instruction"] == "The instruction must be words from the customer's instructions."
    for k, (quote, instruction) in cases.items():  # the import decides every case the same way
        try:
            final_labels._check_tags([{"sign": "gives_up", "message": 1, "quote": quote, "instruction": instruction}],
                                     task, sim)
        except SystemExit:
            assert page[k], k
        else:
            assert page[k] == "", k


# ---- the agent's first mistake on both pages (DEVIATIONS.md, 2026-12-24) ----

def _note_block(page):
    html = (TOOLS / page / "index.html").read_text()
    start = html.index("  const NOTE_SPACES = ")
    return html[start:html.index("  const dropNote", start)]


def test_both_pages_read_the_note_with_the_same_lines_and_show_the_approved_words():
    """Both pages read the agent's first mistake with the same lines, and say what Aakash approved on Dec 24, word
    for word: the line above the tags and the field's label. No tags, no note: the note is dropped when "No sign" is
    pressed or the last tag goes, and never saved without tags."""
    assert _note_block("sim_audit") == _note_block("final")
    assert 'const NOTE_SPACES = " \\t\\n\\r\\f\\v";' in _note_block("final")  # the gate's, as JavaScript writes them
    for page in ("final", "sim_audit"):
        html = (TOOLS / page / "index.html").read_text()
        assert "An ending the agent caused is not a tag." not in html, page
        assert html.count("Tag it even after an agent mistake. Then note the agent's first mistake.") == 1, page
        assert html.count('>The agent\'s first mistake: its message number, or none<input type="text" id="mistake" '
                          'maxlength="40"') == 1, page
        assert html.count("dropNote(d);") == 3, page  # after "No sign" (asked first or not) and a removed tag
        assert html.count('d.none || !d.tags.length ? "" : d.agent_mistake') == 1, page  # what is saved
        assert 'field.hidden = d.none || !d.tags.length;' in html, page  # shown once it has a tag


@pytest.mark.skipif(NODE is None, reason="runs the audit page's own checks in node")
def test_the_audit_page_calls_a_conversation_tagged_only_with_a_valid_note(tmp_path):
    """The audit page's own lines run in node on a made-up conversation: a tagged conversation is done ("tagged")
    only with a note the gate reads as valid, and the page and gate.sim_audit record agree on every note here."""
    html = (TOOLS / "sim_audit" / "index.html").read_text()
    start = html.index("  // ---- what counts as done ----")
    check = _norm_line("sim_audit") + "\n" + html[start:html.index("  function draftOf(", start)]
    call = {"id": "c1", "name": "get_order_details", "arguments": {"order_id": "#W1"}}
    sim = {"messages": [{"role": "assistant", "content": "Hi! How can I help?"},
                        {"role": "user", "content": "Please cancel order one."},
                        {"role": "assistant", "content": "Let me look.", "tool_calls": [call]},
                        {"role": "tool", "content": "Order one: pending"},
                        {"role": "assistant", "content": None, "tool_calls": [call]},
                        {"role": "user", "content": "Thanks, bye."}]}
    task = {"id": "made-up", "user_scenario": {"instructions": {"reason_for_call": "You want to cancel order one."}}}
    item = {"pos": 1, "chat": audit_export.chat_items(sim["messages"]),
            "instructions": [i[2:] if i.startswith("- ") else i for i in transcript.instructions(task)]}
    assert {c["n"] for c in item["chat"] if c["k"] in ("agent", "call")} == {0, 2, 4}
    tag = {"sign": "contradicts", "message": 1, "quote": "cancel order one", "instruction": "cancel order one"}
    notes = ["none", " NONE ", "0", "2", "4", "\t4\n", "", " ", "1", "3", "5", "6", "2, 4", "-2", "two", "\ufeff2",
             "2\u0085", "\x1c2", "\u00a02", "\uff12"]
    (tmp_path / "check.js").write_text(check + """
const S = { drafts: {}, answers: {} }, docId = (item) => "a" + item.pos;
const input = JSON.parse(require("fs").readFileSync(process.argv[2], "utf8"));
const out = { notes: input.notes.map((note) => {
  S.drafts = { a1: { none: false, tags: [input.tag], agent_mistake: note } };
  return [mistakeProblem(input.item, note), stateOf(input.item)];
}) };
S.drafts = {};
S.answers = { a1: { none: false, tags: [input.tag] } }; out.savedWithout = stateOf(input.item);
S.answers = { a1: { none: false, tags: [input.tag], agent_mistake: "4" } }; out.savedWith = stateOf(input.item);
S.answers = { a1: { none: false, tags: [input.tag], agent_mistake: 4 } }; out.savedNumber = stateOf(input.item);
S.answers = { a1: { none: true, tags: [], agent_mistake: "" } }; out.none = stateOf(input.item);
const d = { none: false, tags: [], agent_mistake: "2" }; dropNote(d); out.dropped = d.agent_mistake;
const e = { none: false, tags: [input.tag], agent_mistake: "2" }; dropNote(e); out.kept = e.agent_mistake;
console.log(JSON.stringify(out));
""")
    (tmp_path / "in.json").write_text(json.dumps({"item": item, "tag": tag, "notes": notes}))
    done = subprocess.run([NODE, str(tmp_path / "check.js"), str(tmp_path / "in.json")], capture_output=True,
                          text=True, timeout=60)
    assert done.returncode == 0, done.stderr[-2000:]
    page = json.loads(done.stdout)
    valid = []
    for note, (problem, state) in zip(notes, page["notes"]):
        read = final_labels.read_agent_mistake(note)
        ok = read not in ("", None) and final_labels.mistake_ok(read, sim)
        assert (problem == "") == ok and state == ("tagged" if ok else "half"), note
        valid.append(ok)
    assert valid == [True] * 6 + [False] * 14
    assert page["notes"][8][0] == "Message 1 is not an agent message or tool call."
    assert page["notes"][6][0] == "Give the agent's first mistake, or none."
    assert page["notes"][12][0] == "The agent's first mistake is one message number, or none."
    assert (page["savedWithout"], page["savedWith"], page["savedNumber"], page["none"]) == ("half", "tagged", "half",
                                                                                            "none")
    assert (page["dropped"], page["kept"]) == ("", "2")


def _made_up_audit_item():
    """A made-up conversation as the audit page holds it (0, 2 and 4 are the agent's), and a tag at its customer
    message 1 that meets the tag rules."""
    call = {"id": "c1", "name": "get_order_details", "arguments": {"order_id": "#W1"}}
    messages = [{"role": "assistant", "content": "Hi! How can I help?"},
                {"role": "user", "content": "Please cancel order one."},
                {"role": "assistant", "content": "Let me look.", "tool_calls": [call]},
                {"role": "tool", "content": "Order one: pending"},
                {"role": "assistant", "content": None, "tool_calls": [call]},
                {"role": "user", "content": "Thanks, bye."}]
    task = {"id": "made-up", "user_scenario": {"instructions": {"reason_for_call": "You want to cancel order one."}}}
    item = {"pos": 1, "chat": audit_export.chat_items(messages),
            "instructions": [i[2:] if i.startswith("- ") else i for i in transcript.instructions(task)]}
    return item, {"sign": "contradicts", "message": 1, "quote": "cancel order one", "instruction": "cancel order one"}


@pytest.mark.skipif(NODE is None, reason="runs the audit page's own draftOf in node")
def test_the_audit_page_keeps_the_saved_note_on_reload(tmp_path):
    """b34: after a reload, a conversation's draft starts from its saved answer (draftOf), the note as typed
    included. So a tagged conversation with a valid note stays "tagged", and a bad note shows again to be fixed.
    An answer saved without a note, or with no sign, starts with none."""
    html = (TOOLS / "sim_audit" / "index.html").read_text()
    start = html.index("  // ---- what counts as done ----")
    code = _norm_line("sim_audit") + "\n" + html[start:html.index("  // ---- render ----", start)]
    assert code.count("  function draftOf(") == 1
    item, tag = _made_up_audit_item()
    saved = [{"none": False, "tags": [tag], "agent_mistake": "2"},
             {"none": False, "tags": [tag], "agent_mistake": " NONE "},
             {"none": False, "tags": [tag], "agent_mistake": "1"},  # the customer's message: a bad note
             {"none": False, "tags": [tag]},  # saved before the note came in (DEVIATIONS.md, 2026-12-24)
             {"none": True, "tags": [], "agent_mistake": ""}]
    (tmp_path / "draft.js").write_text(code + """
const S = { drafts: {}, answers: {} }, docId = (item) => "a" + item.pos;
const input = JSON.parse(require("fs").readFileSync(process.argv[2], "utf8"));
console.log(JSON.stringify(input.saved.map((answer) => {
  S.drafts = {}; S.answers = { a1: answer };  // a reload: no draft yet, only the saved answer
  const d = draftOf(input.item);
  return { draft: d, state: stateOf(input.item), kept: draftOf(input.item) === d };
})));
""")
    (tmp_path / "in.json").write_text(json.dumps({"item": item, "saved": saved}))
    done = subprocess.run([NODE, str(tmp_path / "draft.js"), str(tmp_path / "in.json")], capture_output=True,
                          text=True, timeout=60)
    assert done.returncode == 0, done.stderr[-2000:]
    got = json.loads(done.stdout)
    assert [g["draft"]["agent_mistake"] for g in got] == ["2", " NONE ", "1", "", ""]
    assert [g["state"] for g in got] == ["tagged", "tagged", "half", "half", "none"]
    assert got[0]["draft"] == saved[0] and got[4]["draft"] == saved[4] and all(g["kept"] for g in got)


@pytest.mark.skipif(NODE is None, reason="runs each page's own input handler in node")
@pytest.mark.parametrize("page", ["sim_audit", "final"])
def test_typing_the_note_saves_it_on_both_pages(tmp_path, page):
    """b34: each page's own input handler runs in node. Typing the agent's first mistake puts it in the draft as
    typed, checks it and saves it: the audit page with saveSoon, the final page with touched. While answering is
    off (the saved answers are not loaded yet, or the conversation changed on another device), typing changes
    nothing."""
    html = (TOOLS / page / "index.html").read_text()
    head = '  document.addEventListener("input", (ev) => {\n'
    assert html.count(head) == 1, page
    start = html.index(head)
    handler = html[start:html.index("\n  });\n", start) + len("\n  });\n")]
    assert handler.count('if (el.id === "mistake") {') == 1, page
    (tmp_path / "input.js").write_text("""
const handlers = {}, calls = [], drafts = {}, S = { items: [{ pos: 1 }], idx: 0 }, state = { off: false };
const document = { addEventListener: (type, fn) => { handlers[type] = fn; } };
const off = () => state.off, tagProblem = () => "";
const draftOf = (item) => (drafts[item.pos] = drafts[item.pos] || { none: false, tags: [], agent_mistake: "" });
const renderMistakeCheck = () => calls.push(["renderMistakeCheck"]), renderStrip = () => calls.push(["renderStrip"]);
const renderMessagesCheck = () => calls.push(["renderMessagesCheck"]);
const saveSoon = (item) => calls.push(["saveSoon", item.pos]);
const touched = (item, now) => calls.push(["touched", item.pos, now]);
""" + handler + """
handlers.input({ target: { id: "mistake", value: " 4 " } });
const typed = [drafts[1].agent_mistake, calls.splice(0)];
state.off = true;
handlers.input({ target: { id: "mistake", value: "none" } });
console.log(JSON.stringify({ typed, off: [drafts[1].agent_mistake, calls] }));
""")
    done = subprocess.run([NODE, str(tmp_path / "input.js")], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr[-2000:]
    saved = [["renderMistakeCheck"], ["renderStrip"], ["saveSoon", 1]] if page == "sim_audit" else \
        [["renderMistakeCheck"], ["touched", 1, True]]
    assert json.loads(done.stdout) == {"typed": [" 4 ", saved], "off": [" 4 ", []]}


# ---- the exports ----

def test_the_audit_export_gives_the_views_and_rules_the_gate_uses(tmp_path):
    out, n, rules = audit_export.write(tmp_path / "page")
    views, meta = json.loads((out / "views.json").read_text()), json.loads((out / "meta.json").read_text())
    items = sim_audit.queue()
    assert n == len(views) == sim_audit.FIRST and [v["pos"] for v in views] == list(range(1, 21))
    assert all(v["view"] == _sha(sim_audit.view_text(v["pos"], *items[v["pos"] - 1])) for v in views)
    assert rules == meta["rules_version"] == sim_audit.rules_version()
    assert [s["key"] for s in meta["signs"]] == list(final_labels.SIGNS)
    assert meta["rules"].startswith("## The three signs") and "\n## What is not a tag" in meta["rules"]
    # The "Tag rules" sheet holds the new section too, in the doc's order (DEVIATIONS.md, 2026-12-24).
    heads = re.findall(r"(?m)^## (.+)$", meta["rules"])
    assert heads == ["The three signs", "The agent's first mistake", "What is not a tag"]
    assert heads == list(audit_export.RULE_SECTIONS)
    assert "the number of the agent message or tool call" in meta["rules"]
    for view in views[:3]:  # a tag cites the page's message number; the import checks its quote by that number
        msgs = sim_audit._load(*items[view["pos"] - 1])[1]["messages"]
        ns = [c["n"] for c in view["chat"]]
        said = [c for c in view["chat"] if c["k"] == "customer"]
        assert ns == sorted(ns) and all(0 <= n < len(msgs) for n in ns) and said
        assert all(msgs[c["n"]]["role"] == "user" and c["t"] == (msgs[c["n"]]["content"] or "").strip() for c in said)


@pytest.mark.parametrize("plant", ["views", "rules"])
def test_the_audit_export_writes_nothing_when_the_data_names_a_hidden_run(tmp_path, monkeypatch, plant):
    if plant == "views":
        monkeypatch.setattr(transcript, "database_changes", lambda task, messages: ["see data/runs/fix-check"])
    else:
        monkeypatch.setattr(audit_export, "rules_text", lambda: "## The three signs\nAs in persona-vague.")
    with pytest.raises(SystemExit, match="Refusing"):
        audit_export.write(tmp_path / "page")
    assert not (tmp_path / "page").exists()


def test_the_audit_export_can_add_the_other_10_and_keeps_the_first_20(tmp_path, monkeypatch, capsys):
    """DEVIATIONS.md, 2026-12-13: if more than 2 of the first 20 count as tagged, positions 21 to 30 are read too."""
    monkeypatch.setattr(sealed_guard, "_stage", sealed_guard._stage)  # main() installs the guard again
    audit_export.write(tmp_path / "first")
    assert audit_export.main([str(tmp_path / "all"), "--with-other-10"]) == 0
    first, every = (json.loads((tmp_path / d / "views.json").read_text()) for d in ("first", "all"))
    items = sim_audit.queue()
    assert [v["pos"] for v in every] == list(range(1, 31)) and every[:20] == first  # saved tags still match
    assert all(v["view"] == _sha(sim_audit.view_text(v["pos"], *items[v["pos"] - 1])) for v in every[20:])
    assert json.loads((tmp_path / "all" / "meta.json").read_text())["total"] == 30
    assert capsys.readouterr().out.startswith("Wrote 30 views (")


def test_the_label_desk_export_gives_the_sample_view_and_the_rubric(tmp_path):
    out, n, rubric = desk_export.write("sample", tmp_path / "page")
    views, meta = json.loads((out / "views.json").read_text()), json.loads((out / "meta.json").read_text())
    run, task_id = desk_export.SAMPLE
    task, sim = labels._load(run, task_id, 0)
    assert n == 1 and views[0]["pos"] == "sample" and views[0]["view"] == _sha(transcript.render(task, sim))
    assert rubric == meta["rubric_version"] == transcript.rubric_version()
    assert [q["key"] for q in meta["questions"]] == list(labels.QUESTIONS)


def test_the_label_desk_export_writes_nothing_when_the_data_holds_a_persona(tmp_path, monkeypatch):
    text = personas.load_personas()[personas.STYLES[0]]
    monkeypatch.setattr(transcript, "policy", lambda: f"Policy. {text}")
    with pytest.raises(SystemExit, match=re.escape(repr(text[:30]))):  # refused as the text, quotes and all
        desk_export.write("sample", tmp_path / "page")
    assert not (tmp_path / "page").exists()


# ---- reading a pull ----

def test_a_pull_is_a_folder_or_one_file_of_documents(tmp_path):
    docs = [{"pos": 2, "x": "b"}, {"pos": 1, "x": "a"}]
    (tmp_path / "list.json").write_text(json.dumps(docs + [{"pos": "sample"}]))
    (tmp_path / "keyed.json").write_text(json.dumps({"a02": docs[0], "a01": {"id": "a01", "data": docs[1]}}))
    folder = tmp_path / "pull"
    folder.mkdir()
    for d in docs:
        (folder / f"a{d['pos']:02d}.json").write_text(json.dumps(d))
    want = [{"pos": 1, "x": "a"}, {"pos": 2, "x": "b"}]
    assert page_docs.read_docs(tmp_path / "list.json", "a", skip=("sample",)) == want
    assert page_docs.read_docs(tmp_path / "keyed.json", "a") == want
    assert page_docs.read_docs(folder, "a") == want
    (folder / "a03.json").write_text(json.dumps({"pos": 4}))
    with pytest.raises(SystemExit, match="holds place 4"):
        page_docs.read_docs(folder, "a")
    (tmp_path / "twice.json").write_text(json.dumps(docs + docs[:1]))
    with pytest.raises(SystemExit, match="comes twice"):
        page_docs.read_docs(tmp_path / "twice.json", "a")
    with pytest.raises(SystemExit, match="needs \"pos\""):
        page_docs.read_docs(tmp_path / "list.json", "a")


# ---- the audit import ----

def _audit_doc(pos, items, tag=None, note="none"):
    """A page document: no sign, or one tag with the agent's first mistake ("" without tags, as the page saves)."""
    task_id, trial = items[pos - 1]
    doc = {"pos": pos, "view": _sha(sim_audit.view_text(pos, task_id, trial)), "rules": sim_audit.rules_version(),
           "none": tag is None, "tags": [] if tag is None else [tag], "agent_mistake": "" if tag is None else note,
           "saved": "2026-12-13T12:00:00Z"}
    return doc


def _agent_steps(pos, items):
    """The numbers the view shows as "Agent:" or "Agent calls" in the conversation at this place."""
    sim = sim_audit._load(*items[pos - 1])[1]
    return [i for i, m in enumerate(sim["messages"]) if final_labels.mistake_ok(i, sim)]


def _a_tag(pos, items):
    task, sim = sim_audit._load(*items[pos - 1])
    n = next(i for i, m in enumerate(sim["messages"]) if m.get("role") == "user")
    quote = " ".join((sim["messages"][n].get("content") or "").split()[:3])
    rule = " ".join(transcript.instructions(task)[0].split(": ", 1)[1].split()[:3])
    return {"sign": "gives_up", "message": n, "quote": quote, "instruction": rule}


def test_the_audit_import_checks_every_document_then_records_them(tmp_path):
    items, path = sim_audit.queue(), tmp_path / "audit.jsonl"
    docs = [_audit_doc(1, items), _audit_doc(2, items, _a_tag(2, items))]
    assert audit_import.import_tags(docs, items, path, check_only=True) == {"to_record": 2, "same": 0, "recorded": 0}
    assert not path.exists()
    with pytest.raises(SystemExit, match="--backup"):
        audit_import.import_tags(docs, items, path)
    out = audit_import.import_tags(docs, items, path, backup=tmp_path / "backup.jsonl")
    assert out == {"to_record": 2, "same": 0, "recorded": 2}
    done = sim_audit.entries(path)
    assert done[items[0]]["tags"] == [] and done[items[1]]["tags"][0]["sign"] == "gives_up"
    assert done[items[0]]["agent_mistake"] is None and done[items[1]]["agent_mistake"] == "none"
    assert audit_import.import_tags(docs, items, path) == {"to_record": 0, "same": 2, "recorded": 0}
    docs[1]["agent_mistake"] = " NONE "  # the same note, typed otherwise: the same
    assert audit_import.import_tags(docs, items, path) == {"to_record": 0, "same": 2, "recorded": 0}


def test_the_audit_import_records_a_numbered_note_as_that_number(tmp_path):
    """b34: a note that names a message is recorded as that number, an int, and never as "none", typed with spaces
    too. Importing the same documents again finds them the same."""
    items, path = sim_audit.queue(), tmp_path / "audit.jsonl"
    notes = {2: _agent_steps(2, items)[-1], 3: _agent_steps(3, items)[0]}  # the agent's last step, and its first
    docs = [_audit_doc(2, items, _a_tag(2, items), note=str(notes[2])),
            _audit_doc(3, items, _a_tag(3, items), note=f"\t{notes[3]} ")]
    out = audit_import.import_tags(docs, items, path, backup=tmp_path / "backup.jsonl")
    assert out == {"to_record": 2, "same": 0, "recorded": 2}
    done = sim_audit.entries(path)
    got = {pos: done[items[pos - 1]]["agent_mistake"] for pos in notes}  # only the notes, nothing from the chat
    assert got == notes and all(type(n) is int for n in got.values())
    assert audit_import.import_tags(docs, items, path) == {"to_record": 0, "same": 2, "recorded": 0}


FAULTS = {
    "view": lambda d: d.update(view="0" * 12),
    "rules": lambda d: d.update(rules="0" * 12),
    "both": lambda d: d.update(none=True),
    "place": lambda d: d.update(pos=31),
    "quote": lambda d: d["tags"][0].update(quote="words the customer never wrote"),
    "shape": lambda d: d.update(tags=["not a tag"]),
    "changed": lambda d: None,  # recorded already as "no sign", below
    # The agent's first mistake (DEVIATIONS.md, 2026-12-24): needed with tags, refused without them, an agent's
    "no note": lambda d: d.update(agent_mistake=""),
    "a missing note": lambda d: d.pop("agent_mistake"),
    "a note without tags": lambda d: d.update(none=True, tags=[]),
    "a customer's message as the mistake": lambda d: d.update(agent_mistake=str(d["tags"][0]["message"])),
    "two numbers": lambda d: d.update(agent_mistake="0, 2"),
    "another note": lambda d: None,  # recorded already with the same tag and the note "none", below
}


@pytest.mark.parametrize("fault", FAULTS)
def test_the_audit_import_records_nothing_if_one_document_fails(tmp_path, capsys, fault):
    items, path = sim_audit.queue(), tmp_path / "audit.jsonl"
    if fault == "changed":
        sim_audit.record(2, [], True, items=items, path=path)
    if fault == "another note":  # the same tag with another note is never the same (DEVIATIONS.md, 2026-12-24)
        sim_audit.record(2, [_a_tag(2, items)], False, items=items, path=path, agent_mistake="none")
    before = path.read_text() if path.exists() else None
    bad = _audit_doc(2, items, _a_tag(2, items), note=str(_agent_steps(2, items)[0]) if fault == "another note"
                     else "none")
    FAULTS[fault](bad)
    with pytest.raises(SystemExit, match="Nothing recorded: 1 of 2"):
        audit_import.import_tags([_audit_doc(1, items), bad], items, path, backup=tmp_path / "backup.jsonl")
    assert (path.read_text() if path.exists() else None) == before
    lines = capsys.readouterr().out.strip().splitlines()  # a place and a kind of problem, nothing from the chat
    assert lines and all(re.fullmatch(r"\d+ PROBLEM: [a-z ,()]+", line) for line in lines)


def test_the_tag_import_command_checks_then_records(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sealed_guard, "_stage", sealed_guard._stage)  # main() installs the guard again
    monkeypatch.setattr(sim_audit, "AUDIT_PATH", tmp_path / "audit.jsonl")
    pull = tmp_path / "pull.json"
    pull.write_text(json.dumps([_audit_doc(1, sim_audit.queue())]))
    assert audit_import.main([str(pull), "--check"]) == 0
    assert not (tmp_path / "audit.jsonl").exists()
    assert audit_import.main([str(pull), "--backup", str(tmp_path / "backup.jsonl")]) == 0
    out, rules = capsys.readouterr().out.splitlines(), sim_audit.rules_version()
    assert out[0] == f"Documents: 1. To record: 1. Recorded already: 0. Recorded now: 0. Rules {rules}."
    assert out[2] == f"Documents: 1. To record: 1. Recorded already: 0. Recorded now: 1. Rules {rules}."
    assert out[3].startswith("1 of 20 read.") and len(sim_audit.entries(tmp_path / "audit.jsonl")) == 1


def test_the_tag_import_takes_the_other_10_too(tmp_path):
    items, path = sim_audit.queue(), tmp_path / "audit.jsonl"
    docs = [_audit_doc(21, items), _audit_doc(30, items)]
    assert audit_import.import_tags(docs, items, path, backup=tmp_path / "backup.jsonl")["recorded"] == 2
    assert set(sim_audit.entries(path)) == {items[20], items[29]}


# ---- the label desk import ----

def _desk_doc(pos, items, answers=("yes", "no", "no")):
    run, task_id, trial = items[pos - 1]
    return {"pos": pos, "view": _sha(labels.view_text(pos, run, task_id, trial)), "rubric": transcript.rubric_version(),
            "why": {"task_resolved": "made up"}, **dict(zip(labels.QUESTIONS, answers)),
            "saved": "2026-12-13T12:00:00Z"}


def test_the_label_desk_import_checks_every_document_then_records_them(tmp_path):
    items = [("v1", task_id, trial) for task_id, trial in sim_audit.queue()[:3]]  # v1 stands in for the queue
    path = tmp_path / "labels.jsonl"
    docs = [_desk_doc(1, items), _desk_doc(2, items, ("no", "yes", "yes"))]
    with pytest.raises(SystemExit, match="Nothing recorded: 1 of 3"):
        desk_import.import_answers(docs + [{**_desk_doc(3, items), "policy_violation": "maybe"}], items, path,
                                   backup=tmp_path / "b0.jsonl")
    assert not path.exists()
    out = desk_import.import_answers(docs, items, path, backup=tmp_path / "b1.jsonl")
    assert out == {"to_record": 2, "same": 0, "recorded": 2}
    rows = labels.labels(path)
    assert rows[items[1]]["false_success_claim"] == "yes" and rows[items[0]]["reasons"]["task_resolved"] == "made up"
    assert desk_import.import_answers(docs, items, path) == {"to_record": 0, "same": 2, "recorded": 0}
    with pytest.raises(SystemExit, match="Nothing recorded"):
        desk_import.import_answers([_desk_doc(1, items, ("no", "no", "no"))], items, path)


def test_the_answer_import_command_wants_the_50_place_practice_queue(tmp_path, monkeypatch):
    monkeypatch.setattr(sealed_guard, "_stage", sealed_guard._stage)  # main() installs the guard again
    monkeypatch.setattr(labels, "queue", lambda: [("v1", task_id, trial) for task_id, trial in sim_audit.queue()])
    with pytest.raises(SystemExit, match="the queue has 30 places, not 50"):
        desk_import.main([str(tmp_path / "pull.json"), "--check"])
