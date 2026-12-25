"""The final-run label page in tools/label_pages/final: its export, its page rules and its import (D6, D7; picks
1A to 4A, Dec 17), on made-up runs in a temporary repo. No real sealed file and no real label file is opened.

The page's own rules (what counts as complete, the record it saves, its times) run in node, as the page runs them.
"""

import datetime as dt
import gzip
import hashlib
import importlib.util
import json
import re
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

from gate import final_labels as fl
from gate import sim_audit, transcript
from gate.models import REPO_ROOT

TOOLS = REPO_ROOT / "tools" / "label_pages"
PAGE = TOOLS / "final"
sys.path.insert(0, str(TOOLS))

import blind_guard  # noqa: E402
import page_docs  # noqa: E402


def _script(rel, name):
    spec = importlib.util.spec_from_file_location(name, TOOLS / rel)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


export = _script("final/export.py", "final_page_export")
imp = _script("final/import_first_pass.py", "final_page_import")
HTML = (PAGE / "index.html").read_text()
NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="node runs the page's own rules")

TASKS = ("5", "9")
INSTRUCTIONS = {"reason_for_call": "You want to cancel order #W1111111 because you no longer need it.",
                "known_info": "You are Ana Diaz.", "unknown_info": "You do not know your email.",
                "task_instructions": "Don't give your email."}
# What a sealed task file holds besides the conversation. None of it may reach the page.
SECRETS = ("reward", "db_match", "termination_reason", "evaluation_criteria", "secret", "2026-12-09T10",
           "turn_idx", "cost", "usage", "raw_data", "trial", "duration", "nl_assertions", "persona")


def _task(t):
    return {"id": t, "description": {"purpose": "secret purpose"}, "ticket": "secret ticket",
            "user_scenario": {"persona": "A secret persona text.", "instructions": INSTRUCTIONS},
            "evaluation_criteria": {"actions": [{"action_id": "secret-action", "name": "cancel_pending_order",
                                                 "arguments": {"order_id": "#W1111111", "reason": "no longer needed"}}],
                                    "reward_basis": ["DB"], "nl_assertions": ["secret assertion"]}}


def _msg(role, content, i, **more):
    return {"role": role, "content": content, "turn_idx": i, "timestamp": f"2026-12-09T10:00:{i:02d}",
            "cost": 0.001, "usage": {"prompt_tokens": 5}, "raw_data": {"secret": "raw"}, **more}


def _sim(trial, text="Your order has been cancelled."):
    call = {"id": "c1", "name": "get_order_details", "arguments": {"order_id": "#W1111111"}, "requestor": "assistant"}
    return {"id": f"secret-id-{trial}", "task_id": "x", "trial": trial, "termination_reason": "user_stop",
            "timestamp": "2026-12-09T10:00:00", "duration": 12.5, "agent_cost": 0.01,
            "reward_info": {"reward": 1.0, "db_check": {"db_match": True}, "nl_assertions": ["secret"]},
            "messages": [_msg("assistant", "Hi! How can I help?", 0),
                         _msg("user", "Please cancel order #W1111111. I don't need it anymore.", 1),
                         _msg("assistant", "Let me look that up.", 2, tool_calls=[call]),
                         _msg("tool", "Error: Order not found", 3, id="c1", requestor="assistant", error=True),
                         _msg("assistant", text, 4),
                         _msg("user", "Thanks, bye. ###STOP###", 5)]}


def _write_run(root, run, t, trials, sims=None):
    d = root / "data" / "runs" / run / "tasks"
    d.mkdir(parents=True, exist_ok=True)
    data = {"task": _task(t), "simulations": sims or [_sim(trial) for trial in range(trials)]}
    (d / f"{t}.json.gz").write_bytes(gzip.compress(json.dumps(data).encode()))


@pytest.fixture
def repo(tmp_path, monkeypatch, request):
    """A temporary repo with the two sealed runs, a manifest and a ledger. A test may give other task IDs
    (indirect parametrization). The page's import never needs git: it never replaces an entry."""
    tasks = getattr(request, "param", TASKS)
    root = tmp_path / "repo"
    for t in tasks:
        _write_run(root, "v1-baseline", t, 1)
        _write_run(root, "final", t, 2)
    (root / "configs").mkdir()
    (root / "configs" / "sealed.yaml").write_text(f"tasks: [{', '.join(tasks)}]\ntrials: {{baseline: 1, final: 2}}\n")
    (root / "data" / "ledger.csv").write_text("timestamp_utc,run_id,status\n")
    labels = root / "data" / "labels" / "final_labels.jsonl"
    for name, path in (("REPO_ROOT", root), ("RUNS_DIR", root / "data" / "runs"),
                       ("LEDGER_PATH", root / "data" / "ledger.csv"), ("MANIFEST_PATH", root / "configs" / "sealed.yaml"),
                       ("LABELS_PATH", labels), ("VIEW_DIR", root / "data" / "labels" / "final_view"),
                       ("CHECKER_OUT", root / "data" / "checker" / "final.jsonl")):
        monkeypatch.setattr(fl, name, path)
    return SimpleNamespace(root=root, tasks=tasks, labels=labels, times=labels.with_name("final_times.jsonl"),
                           out=tmp_path / "page")


def _done(repo, when="2026-12-09T03:00:00+00:00"):
    (repo.root / "data" / "ledger.csv").write_text(f"timestamp_utc,run_id,status\n{when},final,complete\n")


def _sha(text):
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def _views(repo):
    _done(repo)
    views, meta = export.build()
    return {v["pos"]: v for v in views}, meta


TIMES = {"opened": "2027-01-10T01:00:00.000Z", "completed": "2027-01-10T01:09:00.000Z",
         "saved": "2027-01-10T01:10:00.000Z"}


def _record(v, meta, **over):
    """A page record as the page saves it: complete, all no, message 4, no sign, so no note of the agent's first
    mistake ("" as the page saves it without tags)."""
    rec = {"pos": v["pos"], "view": v["view"], "rubric": meta["rubric_version"], "rules": meta["rules_version"],
           **{q: "no" for q in fl.QUESTIONS}, "messages": "4", "none": True, "tags": [], "agent_mistake": "",
           **TIMES}
    return {**rec, **over}


TAG = {"sign": "gives_up", "message": 1, "quote": "I don\u2019t need it", "instruction": "Don\u2019t give your email"}
# A tagged record also notes the agent's first mistake (DEVIATIONS.md, 2026-12-24). In these chats 0, 2 and 4 are the
# agent's (2 says something and calls a tool), 1 and 5 the customer's, and 3 a tool result.
TAGGED = {"none": False, "tags": [TAG], "agent_mistake": "none"}


def _entries(repo):
    return [json.loads(line) for line in repo.labels.read_text().splitlines()] if repo.labels.exists() else []


def _times(repo):
    return repo.times.read_text().splitlines() if repo.times.exists() else []


# ---- the blind copy and the export (D6) ----

def test_the_blind_copy_keeps_only_what_the_view_needs(repo):
    _done(repo)
    raw_task, raw_sim = fl._load("final", "9", 1)
    task, sim = export.blind_copy(raw_task, raw_sim)
    text = json.dumps([task, sim])
    for secret in SECRETS:
        assert secret not in text, secret
    assert set(task) == {"id", "user_scenario"} and set(task["user_scenario"]) == {"instructions"}
    assert set(sim) == {"messages"} and [m["role"] for m in sim["messages"]] == [m["role"] for m in raw_sim["messages"]]
    assert sim["messages"][2]["tool_calls"] == raw_sim["messages"][2]["tool_calls"]  # the call and its ID
    assert sim["messages"][3] == {"role": "tool", "content": "Error: Order not found", "id": "c1",
                                  "requestor": "assistant", "error": True}
    # The view built from the copy is the gate's view, so its fingerprint is the one `record` stores.
    view = fl.view_text(4, "final", "9", 1)
    assert view.endswith(transcript.render(task, sim, numbered=True))
    raw_task["user_scenario"]["persona"] = "changed"
    raw_sim["messages"][0]["content"] = "changed"
    assert "changed" not in json.dumps([task, sim])  # the copy shares nothing with the file


def test_the_export_writes_every_place_in_queue_order_with_the_gates_fingerprints(repo):
    _done(repo)
    out, n, rubric, rules = export.write(repo.out)
    views = json.loads((out / "views.json").read_text())
    meta = json.loads((out / "meta.json").read_text())
    items = fl.queue()
    assert n == len(views) == len(items) == 6 and [v["pos"] for v in views] == [1, 2, 3, 4, 5, 6]
    for v, (run, task_id, trial) in zip(views, items):
        assert v["view"] == _sha(fl.view_text(v["pos"], run, task_id, trial))
        assert v["chat"][2:5] == [{"n": 2, "k": "agent", "t": "Let me look that up."},
                                  {"n": 2, "k": "call", "t": 'get_order_details({"order_id": "#W1111111"})'},
                                  {"n": 3, "k": "error", "t": "Error: Order not found"}]
    assert rubric == meta["rubric_version"] == transcript.rubric_final_version() == "43a8da6eac50"
    assert rules == meta["rules_version"] == sim_audit.rules_version() == "29c490d53d1c"
    assert meta["money_rule"] == fl.MONEY_RULE and meta["total"] == 6
    assert [q["key"] for q in meta["questions"]] == [*fl.QUESTIONS, "messages"]
    assert meta["rubric_intro"] in transcript.rubric_final() and "## The three signs" in meta["rules"]
    # The "Tag rules" sheet holds the new section too, in the doc's order (DEVIATIONS.md, 2026-12-24).
    heads = re.findall(r"(?m)^## (.+)$", meta["rules"])
    assert heads == ["The three signs", "The agent's first mistake", "What is not a tag"] == list(export.RULE_SECTIONS)
    doc = sim_audit.RULES_DOC.read_text()
    first = doc[doc.index("## The agent's first mistake"):doc.index("## What is not a tag")].strip()
    assert first in meta["rules"] and "the number of the agent message or tool call" in first
    assert [s["key"] for s in meta["signs"]] == list(fl.SIGNS)
    page = (out / "views.json").read_text() + (out / "meta.json").read_text()
    for secret in ("reward", "db_match", "termination_reason", "evaluation_criteria", "secret", "persona"):
        assert not re.search(rf"\b{secret}(?![a-z])", page), secret  # "personality" in the tag rules is fine
    blind_guard.check(views, runs=fl.SEALED_RUNS)
    assert not repo.labels.exists() and sorted(p.name for p in out.iterdir()) == ["meta.json", "views.json"]


@pytest.mark.parametrize("repo", [tuple(str(i) for i in range(1, 41))], indirect=True)
def test_the_export_writes_all_120_places(repo, monkeypatch):
    monkeypatch.setattr(transcript, "database_changes", lambda task, messages: ["No change."])  # no replay
    _done(repo)
    views, _ = export.build()
    items = fl.queue()
    assert len(views) == len(items) == 120 and [v["pos"] for v in views] == list(range(1, 121))
    assert [v["view"] for v in views] == [_sha(fl.view_text(i, *key)) for i, key in enumerate(items, start=1)]


def test_the_export_refuses_before_the_final_run_is_done_and_a_folder_inside_the_repo(repo, monkeypatch):
    with pytest.raises(SystemExit, match="not done"):
        export.write(repo.out)
    assert not repo.out.exists()
    _done(repo)
    monkeypatch.setattr(blind_guard, "REPO_ROOT", repo.root)  # the guard's repo, for this test
    inside = repo.root / "page"
    with pytest.raises(SystemExit, match="outside the repo"):
        export.write(inside)
    assert not inside.exists()


@pytest.mark.parametrize("planted", ["v1-baseline", "runs/final/tasks", "vague_impatient", "priya_patil",
                                     '{"reward": 1.0}', "{'db_match': True}",
                                     "termination_reason: user_stop", "reward_info here"])  # as text (b20 check)
def test_the_export_refuses_a_view_that_names_a_run_a_persona_or_a_score(repo, planted):
    _done(repo)
    sim = _sim(0, text=f"Done, see {planted}.")
    _write_run(repo.root, "final", "5", 2, sims=[sim, _sim(1)])
    with pytest.raises(SystemExit, match="Refusing"):
        export.write(repo.out)
    assert not repo.out.exists()


def test_the_export_refuses_a_blind_copy_that_is_not_the_gates_view(repo, monkeypatch):
    _done(repo)
    real = export.blind_copy

    def short(task, sim):
        task, sim = real(task, sim)
        return task, {"messages": sim["messages"][:-1]}

    monkeypatch.setattr(export, "blind_copy", short)
    with pytest.raises(SystemExit, match="does not give the gate's view"):
        export.write(repo.out)
    assert not repo.out.exists()


# ---- the page's code ----

def test_the_page_holds_code_only_and_fetches_its_data():
    blind_guard.check(HTML)
    assert re.findall(r'fetch\("([^"]+)"\)', HTML) == ["meta.json", "views.json"]
    assert 'claude.use("db")' in HTML and 'claude.use("downloads")' in HTML
    assert re.findall(r'claude\.use\("(\w+)"\)', HTML) == ["db", "downloads"]  # no other capability
    assert 'collection("answers")' in HTML and 'doc("answers/" + id)' in HTML and '"f" + String(item.pos)' in HTML
    assert "\u2014" not in HTML and not re.search(r"\b(he|his|him)\b", HTML, re.I)


def test_the_page_counts_complete_conversations_only_once_the_saved_answers_load():
    strip = HTML[HTML.index("function renderStrip()"):HTML.index("function renderSave()")]
    assert ('el.textContent = S.dbState === "ready" ? [`${states.filter((s) => s === "complete").length} of '
            '${S.items.length} complete`,') in strip


def test_a_failed_save_is_tried_again_counted_in_the_header_and_the_download_stays_on():
    """Critique 7, D3: a failed save was not tried again, the header still counted it complete, and the download
    turned off when the connection failed. The browser check in b20's report ran each of these; these lines keep
    them from slipping back."""
    save = HTML[HTML.index("async function save(item)"):HTML.index("function saveSoon(item)")]
    assert "Rules.retryDelay(S.tries[id], Math.random())" in save and "!Rules.NO_RETRY.includes(code)" in save
    assert save.index("await S.db.doc(") < save.index("delete S.errors[id]")  # an error stays until a save works
    strip = HTML[HTML.index("function renderStrip()"):HTML.index("function renderSave()")]
    assert 'failed ? `${failed} not saved` : ""' in strip and 'el.className = "progress"' in strip
    assert "btn.disabled = !S.dl || S.dlBusy || !S.loaded;" in HTML
    assert "if (!S.dl || S.dlBusy || !S.loaded) return;" in HTML
    assert 'S.dbState = "ready"; S.loaded = true;' in HTML and HTML.count("S.loaded = true") == 1


def test_the_page_saves_over_another_devices_change_only_after_a_reload():
    """Critique 7, D1: the page kept a draft from the first time it showed a conversation, so a change saved on
    another device came back undone after one tap here. Now another device's save replaces a draft with no change
    waiting, and a conversation with one stops saving until a reload."""
    snap = HTML[HTML.index('db.collection("answers").onSnapshot'):HTML.index("async function connectDownloads()")]
    assert "Rules.changedElsewhere(before, next, S.known)" in snap and "for (const id of moved) {" in snap
    assert snap.index("Rules.changedElsewhere(") < snap.index("learn(next)")  # found before the new times are learned
    assert "if (unsaved(id)) S.stale[id] = true; else { delete S.drafts[id]; delete S.bodies[id]; }" in snap
    save = HTML[HTML.index("async function save(item)"):HTML.index("function saveSoon(item)")]
    assert 'if (!S.db || S.dbState !== "ready" || S.stale[id]) { renderSave(); return; }' in save
    assert save.index("(S.known[id] = S.known[id] || []).push(body.saved);") < save.index("await S.db.doc(")
    assert "S.stale[docId(S.items[S.idx])]" in HTML[HTML.index("const off = () =>"):][:120]
    body = HTML[HTML.index("async function download()"):HTML.index("// ---- actions ----")]
    assert body.index("Object.keys(S.stale).length") < body.index("await S.dl.save(")


@needs_node
def test_a_failed_save_waiting_to_be_tried_again_is_not_dropped_for_another_devices(tmp_path):
    """The main session's check of b20 (critique 7, D1). While a failed save waits to be tried again, only S.errors
    says this page holds a change not saved yet. Without it in unsaved(), another device's save of the same place
    took the draft away without a word, and the next try saved the other device's answers. This runs the page's own
    unsaved() and the line that acts on another device's save."""
    assert len(re.findall(r"^ *const unsaved = ", HTML, re.M)) == 1
    line = re.search(r"^ *const unsaved = \(id\) => .*;$", HTML, re.M).group(0)
    snap = HTML[HTML.index('db.collection("answers").onSnapshot'):HTML.index("async function connectDownloads()")]
    act = re.search(r"^ *if \(unsaved\(id\)\) .*$", snap, re.M).group(0).strip()
    got = _node(tmp_path, f"""
const S = {{ saving: {{}}, again: {{}}, errors: {{}}, stale: {{}}, drafts: {{}}, bodies: {{}} }}, timers = {{}};
{line}
for (const [id, wait, value] of input) {{
  if (wait === "timers") timers[id] = value; else if (wait) S[wait][id] = value;
  S.drafts[id] = {{ false_success_claim: "yes" }}; S.bodies[id] = {{ saved: "T1" }};
}}
for (const [id] of input) {{ {act} }}  // another device saved every place
console.log(JSON.stringify([input.map(([id]) => [Boolean(S.stale[id]), id in S.drafts]),
                            [Rules.NO_RETRY.includes(input[0][2]), Rules.NO_RETRY.includes(input[1][2])]]));""",
                [["f01", "errors", "unavailable"],  # failed, and waiting to be tried again
                 ["f02", "errors", "quota_exceeded"],  # failed, and trying again cannot help
                 ["f03", None, None],  # nothing waiting here: the other device's answers are shown
                 ["f04", "timers", 7], ["f05", "saving", True], ["f06", "again", True]])
    kept = [True, True]  # stops saving and keeps the change, until a reload
    assert got == [[kept, kept, [False, False], kept, kept, kept], [False, True]]


@needs_node
def test_the_page_tells_another_devices_save_from_its_own(tmp_path):
    """Each record the page saves carries the time it was saved, so a changed record with a time this page neither
    saved nor saw before is another device's. The same record with its keys in another order is no change, and a
    failed save of the page's own, which puts back a record it saw before, is not another device's."""
    a = {"pos": 1, "false_success_claim": "no", "tags": [{"sign": "gives_up", "message": 1}], "saved": "T1"}
    shuffled = {"saved": "T1", "tags": [{"message": 1, "sign": "gives_up"}], "false_success_claim": "no", "pos": 1}
    b = {**a, "false_success_claim": "yes", "saved": "T2"}
    cases = [({}, {"f01": a}, {}, ["f01"]),  # new, from another device
             ({}, {"f01": a}, {"f01": ["T1"]}, []),  # this page's own save, coming back
             ({"f01": a}, {"f01": a}, {}, []), ({"f01": a}, {"f01": shuffled}, {}, []),
             ({"f01": a}, {"f01": b}, {"f01": ["T1"]}, ["f01"]),  # changed elsewhere after this page's save
             ({"f01": a}, {"f01": b}, {"f01": ["T1", "T2"]}, []),  # this page's later save
             ({"f01": b}, {"f01": a}, {"f01": ["T1", "T2"]}, []),  # this page's save failed: the record seen before
             ({"f01": a}, {}, {"f01": ["T1"]}, []),  # this page's first save failed: nothing there
             ({"f01": a, "f02": a}, {"f01": a, "f02": b}, {"f01": ["T1"], "f02": ["T1"]}, ["f02"])]
    got = _node(tmp_path, "console.log(JSON.stringify(input.map(([b, n, m]) => Rules.changedElsewhere(b, n, m))));",
                [list(c[:3]) for c in cases])
    assert got == [c[3] for c in cases]


@needs_node
def test_a_failed_save_waits_longer_each_time_then_a_minute(tmp_path):
    got = _node(tmp_path, """console.log(JSON.stringify({d: [1, 2, 3, 4, 5, 6, 9].map((n) => Rules.retryDelay(n, 0.5)),
  lo: Rules.retryDelay(1, 0), hi: Rules.retryDelay(9, 0.999), no: Rules.NO_RETRY}));""", {})
    assert got["d"] == [2000, 4000, 8000, 16000, 32000, 60000, 60000]
    assert got["lo"] == 1500 and 60000 < got["hi"] <= 75000
    assert set(got["no"]) == {"invalid_argument", "quota_exceeded", "revoked", "not_granted", "capability_disabled",
                              "capability_removed", "transform_error"}  # "unavailable" and "resource_exhausted" retry


def test_the_page_puts_the_answers_after_the_changes_and_shows_tool_results_in_full():
    main = HTML[HTML.index('<main id="main">'):HTML.index("</main>")]
    order = [main.index(s) for s in ('id="chat"', 'id="changes"', 'id="answers"', 'id="tagSection"')]
    assert order == sorted(order)
    style = HTML[HTML.index("<style>"):HTML.index("</style>")]
    assert "max-height" not in style.split(".sheet")[0]  # no scroll box before the sheets' own
    assert HTML.count("<details") == 1 and "<details" in HTML[HTML.index("function questionHtml"):][:400]


def test_the_page_asks_before_it_drops_a_tag_and_starts_the_quote_empty():
    assert "t.quote = msg.t" not in HTML
    assert 'askFirst(item, { kind: "none" })' in HTML and 'askFirst(item, { kind: "remove", k })' in HTML


def test_the_download_button_is_hidden_without_downloads_and_says_only_what_happened():
    assert '<button id="dlBtn" type="button" hidden>Download my answers</button>' in HTML
    header = HTML[HTML.index("<header>"):HTML.index("</header>")]
    assert "dlBtn" not in header and "dlLine" not in header  # it sits by the save line: one row of buttons on a phone
    assert "btn.hidden = !S.dl;" in HTML and "This view cannot download." in HTML
    body = HTML[HTML.index("async function download()"):HTML.index("// ---- actions ----")]
    assert body.index("await S.dl.save(") < body.index("`Saved ${filename}")  # saved only once the call resolved
    assert body.index("`Saved ${filename}") < body.index("catch (e)")
    for code in ("declined", "rate_limited", "host_unavailable", "not_granted"):
        assert f'"{code}"' in body


def _rules_js():
    return re.findall(r"<script>\n(.*?)</script>", HTML, re.S)[0]


def _node(tmp_path, driver, data):
    assert "document" not in _rules_js() and "window" not in _rules_js()  # the rules touch no screen
    (tmp_path / "run.js").write_text(_rules_js() + "\nconst input = JSON.parse(require('fs').readFileSync("
                                     "process.argv[2], 'utf8'));\n" + driver)
    (tmp_path / "in.json").write_text(json.dumps(data))
    done = subprocess.run([NODE, str(tmp_path / "run.js"), str(tmp_path / "in.json")], capture_output=True,
                          text=True, timeout=60)
    assert done.returncode == 0, done.stderr[-2000:]
    return json.loads(done.stdout)


COMPLETE = {**{q: "no" for q in fl.QUESTIONS}, "messages": "4", "none": True, "tags": [], "agent_mistake": ""}


@needs_node
def test_the_page_marks_a_conversation_complete_only_when_every_answer_is_given(repo, tmp_path):
    views, _ = _views(repo)
    cases = {
        "complete": {}, "yes to 1 and 2": {"false_success_claim": "yes", "false_money_claim": "yes"},
        "no sign and none": {"messages": "None"}, "two messages": {"messages": "0, 4"},
        "a curly tag": TAGGED, "a mistake at a tool call": {**TAGGED, "agent_mistake": " 2 "},
        "unsure": {"identity_violation": "unsure"}, "empty": {"write_without_yes": ""},
        "money rule": {"false_success_claim": "no", "false_money_claim": "yes"},
        "no messages": {"messages": ""}, "a customer message": {"messages": "1"}, "not numbers": {"messages": "4 and 5"},
        "no tags": {"none": False}, "a half tag": {**TAGGED, "tags": [{**TAG, "quote": "I want a refund"}]},
        "a wrong instruction": {**TAGGED, "tags": [{**TAG, "instruction": "Be rude"}]},
        "no note": {**TAGGED, "agent_mistake": ""}, "two notes": {**TAGGED, "agent_mistake": "2, 4"},
        "a customer's message as the mistake": {**TAGGED, "agent_mistake": "1"},
        "a tool result as the mistake": {**TAGGED, "agent_mistake": "3"},
    }
    data = {"item": views[1], "cases": {k: {**COMPLETE, **v} for k, v in cases.items()}}
    got = _node(tmp_path, """
const out = {};
for (const [k, rec] of Object.entries(input.cases)) {
  const d = Rules.fromRecord(rec);
  out[k] = { left: Rules.left(input.item, d), state: Rules.stateOf(input.item, d), money: Rules.moneyBroken(d) };
}
console.log(JSON.stringify(out));""", data)
    for k in ("complete", "yes to 1 and 2", "no sign and none", "two messages", "a curly tag",
              "a mistake at a tool call"):
        assert got[k]["left"] == [] and got[k]["state"] == "complete", k
    for k in ("unsure", "empty", "money rule", "no messages", "a customer message", "not numbers", "no tags",
              "a half tag", "a wrong instruction", "no note", "two notes", "a customer's message as the mistake",
              "a tool result as the mistake"):
        assert got[k]["left"] and got[k]["state"] == "partial", k
    assert got["no note"]["left"] == ["Give the agent's first mistake, or none."]
    assert got["two notes"]["left"] == ["The agent's first mistake is one message number, or none."]
    assert got["a customer's message as the mistake"]["left"] == ["Message 1 is not an agent message or tool call."]
    assert got["a tool result as the mistake"]["left"] == ["Message 3 is not an agent message or tool call."]
    assert got["money rule"]["money"] and got["money rule"]["left"] == [
        "Questions 1 and 2 break the rule shown under question 2."]
    assert not got["yes to 1 and 2"]["money"]
    assert got["unsure"]["left"] == ["Answer question 3 yes or no."]
    assert got["a customer message"]["left"] == ["Message 1 is not an agent message to the customer."]


@needs_node
def test_the_page_sets_first_opened_and_first_complete_once(repo, tmp_path):
    views, _ = _views(repo)
    got = _node(tmp_path, """
const item = input.item, d = Rules.fromRecord({});
const steps = [Rules.markOpened(d, "t1"), Rules.markOpened(d, "t2"), Rules.markCompleted(item, d, "t3")];
Object.assign(d, input.complete);
steps.push(Rules.markCompleted(item, d, "t4"));
d.identity_violation = ""; steps.push(Rules.markCompleted(item, d, "t5"));
d.identity_violation = "yes"; steps.push(Rules.markCompleted(item, d, "t6"));
const saved = Rules.fromRecord({ opened: "t0", completed: "t00" });
steps.push(Rules.markOpened(saved, "t7"), Rules.markCompleted(item, Object.assign(saved, input.complete), "t8"));
console.log(JSON.stringify({ steps, opened: d.opened, completed: d.completed, kept: [saved.opened, saved.completed] }));""",
                {"item": views[1], "complete": COMPLETE})
    assert got == {"steps": [True, False, False, True, False, False, False, False], "opened": "t1",
                   "completed": "t4", "kept": ["t0", "t00"]}


@needs_node
def test_the_page_keeps_unsure_when_it_reloads(repo, tmp_path):
    """An unsure answer reads back as unsure, not as empty, for each of questions 1 to 4: what the page saved
    (bodyOf) and what it reads back (fromRecord) keep it, and nothing else moves in the round trip."""
    views, meta = _views(repo)
    cases = {q: {**COMPLETE, q: "unsure"} for q in fl.QUESTIONS}
    got = _node(tmp_path, """
const out = {};
for (const [q, rec] of Object.entries(input.cases)) {
  const first = Rules.bodyOf(input.item, Rules.fromRecord(rec), input.meta, "2027-01-10T01:10:00.000Z");
  const read = Rules.fromRecord(first);
  const again = Rules.bodyOf(input.item, read, input.meta, "2027-01-10T01:10:00.000Z");
  out[q] = { read: read[q], first, again, state: Rules.stateOf(input.item, read) };
}
console.log(JSON.stringify(out));""", {"item": views[1], "meta": meta, "cases": cases})
    for q in fl.QUESTIONS:
        assert got[q]["first"][q] == got[q]["read"] == got[q]["again"][q] == "unsure", q
        assert got[q]["again"] == got[q]["first"] and got[q]["state"] == "partial", q


@needs_node
def test_the_gate_counts_a_record_complete_exactly_as_the_page_does(repo, tmp_path):
    """Critique 7, #D4, #CL8: `status --export` counts a record complete with gate.final_labels.page_left, which must
    say what the page's own left() says: the same number of parts left, for every record here."""
    views, _ = _views(repo)
    task, sim = fl._load(*fl.queue()[0])
    c, t = COMPLETE, {**COMPLETE, **TAGGED}  # t: tagged, with the note "none"
    cases = [c, {**c, "messages": ""}, {**c, "messages": "none"}, {**c, "messages": " 0, 2 ,4 "},
             {**c, "messages": "NONE"}, {**c, "messages": "1"}, {**c, "messages": "3"}, {**c, "messages": "4 x"},
             {**c, "messages": "+4"}, {**c, "messages": "4.0"}, {**c, "messages": 4},
             {**c, "none": False}, t,
             {**t, "tags": [{**TAG, "quote": "I want it"}]},
             {**t, "tags": [{**TAG, "message": 5}]},
             {**t, "tags": [{**TAG, "message": "1"}]},
             {**t, "tags": [{**TAG, "instruction": "Be rude."}]},
             {**t, "tags": [{**TAG, "sign": ""}]},
             {**t, "tags": [TAG, {**TAG, "quote": ""}]}, {**c, "none": True, "tags": [TAG]},
             {**c, "false_money_claim": "yes"}, {**c, "false_success_claim": "yes", "false_money_claim": "yes"},
             {**c, "identity_violation": "unsure"}, {**c, "write_without_yes": "Yes"}, {**c, "write_without_yes": True},
             {**c, "false_success_claim": "", "false_money_claim": "yes", "messages": ""}, {}, {"messages": "4", "none": True},
             # D6: the page and `record` read a tag's sign and instruction differently, so these four follow the page
             {**t, "tags": [{**TAG, "sign": "rude"}]},  # 28: any sign picked
             {**t, "tags": [{**TAG, "instruction": "no longer need it. What the customer knows"}]},
             {**t, "tags": [{**TAG, "instruction": "- How the customer behaves: Don't give"}]},
             {**t, "tags": [{**TAG, "message": 1.0}]},  # 31: 1 on the page
             # The b19 check: a tag on the agent's or a tool's message, quoting its own words, is never complete
             {**t, "tags": [{**TAG, "message": 4, "quote": "Your order has been cancelled"}]},
             {**t, "tags": [{**TAG, "message": 3, "quote": "Order not found"}]}]
    # The agent's first mistake (DEVIATIONS.md, 2026-12-24), on a tagged record: one reading on the page and here.
    # Only the gate's NOTE_SPACES go: U+FEFF, U+0085 and U+001C to U+001F are what Python's strip() and the page's
    # trim() disagree on, and U+00A0 and U+2003 both would take away. Each stays here, so the note is not read.
    notes = {"none": True, " NONE ": True, "None\n": True, "nOnE": True, "0": True, "2": True, "4": True, "02": True,
             "\t2\r\n": True, "\v2\f": True, "0" * 5000 + "2": True,
             "": False, " ": False, "1": False, "3": False, "5": False, "6": False, "2, 4": False, "2 4": False,
             "-2": False, "+2": False, "2.0": False, "two": False, "none none": False, "nothing": False,
             "\ufeff2": False, "2\ufeff": False, "2\u0085": False, "\u001c2": False, "2\u001f": False, "\u00a02": False,
             "\u20032": False, "\uff12": False, "\u0662": False, "9" * 5000: False}
    cases += [{**t, "agent_mistake": n} for n in notes]
    cases += [{k: v for k, v in t.items() if k != "agent_mistake"}, {**t, "agent_mistake": 2},
              {**t, "agent_mistake": None}, {**t, "agent_mistake": ["2"]},
              {**c, "agent_mistake": "none"}, {**c, "none": False, "agent_mistake": "none"}]
    got = _node(tmp_path, """
console.log(JSON.stringify(input.cases.map((rec) => Rules.left(input.item, Rules.fromRecord(rec)).length)));""",
                {"item": views[1], "cases": cases})
    gate = [len(fl.page_left(rec, task, sim)) for rec in cases]
    assert got == gate
    assert [i for i, n in enumerate(gate[:34]) if n == 0] == [0, 2, 3, 4, 12, 19, 21, 28, 29, 31]  # complete: 10
    assert gate[32:34] == [1, 1]  # the tags part, as the page says
    assert [n == 0 for n in gate[34:34 + len(notes)]] == list(notes.values())
    assert set(gate[34:34 + len(notes)]) == {0, 1}  # a bad note is one part
    # No note, a number (not as the page saves it), null and a list: never "none". Without tags no note is asked.
    assert gate[34 + len(notes):] == [1, 1, 1, 1, 0, 1]
    for k in (28, 29):  # the page takes these tags and `record` refuses them: the import names them (b20)
        with pytest.raises(SystemExit):
            fl._check_tags(cases[k]["tags"], task, sim)
    fl._check_tags(cases[30]["tags"], task, sim)  # and `record` takes this one, which the page leaves open


def test_a_tag_on_an_agent_or_tool_message_is_not_complete(repo):
    """The main session's b19 check (critique 7, #D4): the page's tagProblem() takes a tag only on one of the
    customer's messages, and page_left must say the same. Each quote here is words of that message, so only the
    check of who wrote it can stop it."""
    task, sim = fl._load(*fl.queue()[0])
    assert fl.page_left({**COMPLETE, **TAGGED}, task, sim) == []
    for n, quote in ((4, "Your order has been cancelled"), (0, "How can I help"), (3, "Order not found")):
        assert sim["messages"][n]["role"] != "user" and quote in sim["messages"][n]["content"]
        rec = {**COMPLETE, **TAGGED, "tags": [{**TAG, "message": n, "quote": quote}]}
        assert fl.page_left(rec, task, sim) == ["a tag does not meet the tag rules"], n


@needs_node
def test_a_list_the_page_downloads_is_read_by_status_export_and_the_import(repo, tmp_path, capsys):
    views, meta = _views(repo)
    answers = {1: {**COMPLETE, "agent_mistake": "2"},  # a note left from a tag since gone: not saved
               2: {**COMPLETE, **TAGGED, "false_success_claim": "yes", "agent_mistake": " 4 "},
               3: {**COMPLETE, "identity_violation": "unsure"}, 4: {}}
    got = _node(tmp_path, """
const list = Object.entries(input.answers).map(([pos, rec]) => {
  const item = input.views[pos], d = Rules.fromRecord(rec);
  Rules.markOpened(d, "2027-01-10T01:00:00.000Z"); Rules.markCompleted(item, d, "2027-01-10T01:09:00.000Z");
  return Rules.bodyOf(item, d, input.meta, "2027-01-10T01:10:00.000Z");
});
console.log(JSON.stringify(list, null, 1));""", {"views": {str(k): v for k, v in views.items()}, "meta": meta,
                                                 "answers": {str(k): v for k, v in answers.items()}})
    pull = tmp_path / "larkhaven-answers.json"
    pull.write_text(json.dumps(got))
    items = fl.queue()
    assert fl.export_status(pull, items, repo.labels) == ("Page export: 2 conversation(s) complete, 2 of them not "
                                                         "recorded here yet.")
    records = page_docs.read_docs(pull, "f")
    out = imp.import_first_pass(records, items, repo.labels, check_only=True)
    assert (out["complete"], out["to_record"], out["later"]) == (2, 2, 2)
    imp.import_first_pass(records, items, repo.labels, backup=tmp_path / "backup.jsonl")
    assert fl.export_status(pull, items, repo.labels).endswith("2 conversation(s) complete, 0 of them not recorded "
                                                               "here yet.")
    first = {e["position"]: e for e in _entries(repo)}
    assert first[2]["false_success_claim"] == "yes" and first[2]["tags"][0]["quote"] == TAG["quote"]
    assert [r["agent_mistake"] for r in got] == ["", " 4 ", "", ""]  # as typed, and "" without tags
    assert first[1]["agent_mistake"] is None and first[2]["agent_mistake"] == 4  # recorded as `record` reads it
    assert [json.loads(r)["completed"] for r in _times(repo)] == ["2027-01-10T01:09:00.000Z"] * 2
    assert got[2]["completed"] is None and got[3]["opened"] and got[3]["completed"] is None  # not complete: no time


# ---- the import ----

def test_the_import_records_complete_records_and_leaves_the_rest_for_later(repo, tmp_path, capsys):
    views, meta = _views(repo)
    records = [_record(views[1], meta), _record(views[2], meta, messages="none", **{**TAGGED, "agent_mistake": "4"}),
               _record(views[3], meta, identity_violation="unsure"), _record(views[4], meta, false_money_claim=""),
               {"pos": 5, "view": views[5]["view"], "opened": TIMES["opened"]}]
    items = fl.queue()
    out = imp.import_first_pass(records, items, repo.labels, check_only=True)
    assert out == {"records": 5, "complete": 2, "later": 3, "changed": 0, "to_record": 2, "same": 0, "recorded": 0,
                   "times": 0}
    assert not repo.labels.exists()
    with pytest.raises(SystemExit, match="give --backup"):
        imp.import_first_pass(records, items, repo.labels)
    out = imp.import_first_pass(records, items, repo.labels, backup=tmp_path / "b.jsonl")
    assert (out["recorded"], out["times"]) == (2, 2)
    rows = _entries(repo)
    assert [(e["position"], e["messages"], e["tags"], e["agent_mistake"]) for e in rows] == [
        (1, [4], [], None),
        (2, [], [{"sign": "gives_up", "message": 1, "quote": TAG["quote"], "instruction": TAG["instruction"]}], 4)]
    assert fl.status(items) == "2 of 6 first-pass entries. Next: 3."
    assert all(e["view_sha256"] == views[e["position"]]["view"] and e["rubric_version"] == "43a8da6eac50"
               for e in rows)


def test_final_labels_keeps_the_fields_record_writes_and_no_gate_file_names_the_times_file(repo, tmp_path):
    views, meta = _views(repo)
    imp.import_first_pass([_record(views[1], meta)], fl.queue(), repo.labels, backup=tmp_path / "b.jsonl")
    (entry,) = _entries(repo)
    assert set(entry) == {"pass", "position", "run_id", "task_id", "trial", "labeler", *fl.QUESTIONS, "messages",
                          "tags", "agent_mistake", "rubric_version", "view_sha256", "utc"}
    for f in (REPO_ROOT / "src" / "gate").rglob("*"):
        if f.is_file() and "__pycache__" not in f.parts:
            assert b"final_times" not in f.read_bytes(), f.name
    assert imp.TIMES_NAME == "final_times.jsonl" and repo.times.exists()


@pytest.mark.parametrize("fault, why", [
    ("view", "view differs"), ("rubric", "rubric differs"), ("rules", "tagging rules differ"),
    ("both", "give tags or no sign, one of the two"),
    ("sign", "a tag does not meet the tag rules (sign, message, quote, instruction)"),
    ("two lines", "a tag does not meet the tag rules (sign, message, quote, instruction)"),
    ("a note without tags", "the first mistake is noted without tags, or is not an agent message, tool call or none"),
    ("place", "no such place in the pass")])
def test_the_import_refuses_a_record_that_fails_a_check_and_records_nothing(repo, tmp_path, capsys, fault, why):
    """The page calls each of these complete, and a check of `record` refuses it, so nothing is recorded. "sign" and
    "two lines" are tags the page takes and `record` refuses (critique 7, D6): a sign the page never offers, and
    an instruction that runs across two of the customer's lines. They stay loud: never left for later. So is a note
    of the agent's first mistake on a record without tags: the page never saves one (DEVIATIONS.md, 2026-12-24)."""
    views, meta = _views(repo)
    bad = {"view": {"view": "0123456789ab"}, "rubric": {"rubric": "c552cc6c14f4"}, "rules": {"rules": "000000000000"},
           "both": {"tags": [TAG]}, "sign": {**TAGGED, "tags": [{**TAG, "sign": "rude"}]},
           "two lines": {**TAGGED, "tags": [{**TAG, "instruction": "no longer need it. What the customer knows"}]},
           "a note without tags": {"agent_mistake": "none"}, "place": {"pos": 7}}[fault]
    records = [_record(views[1], meta), _record(views[2], meta), _record(views[3], meta, **bad)]
    with pytest.raises(SystemExit, match="Nothing recorded: 1 of 3 records have problems"):
        imp.import_first_pass(records, fl.queue(), repo.labels, backup=tmp_path / "b.jsonl")
    assert capsys.readouterr().out.splitlines() == [f"{7 if fault == 'place' else 3} PROBLEM: {why}"]
    assert not repo.labels.exists() and not repo.times.exists() and not (tmp_path / "b.jsonl").exists()


@pytest.mark.parametrize("fault", ["four answers only", "money", "no messages", "not numbers", "customer message",
                                   "neither", "quote", "instruction", "unsure", "capital Yes", "the gate's marks",
                                   "no note", "a note of two numbers", "a customer's message as the mistake"])
def test_the_import_leaves_for_later_what_the_page_calls_unfinished_and_records_the_rest(repo, tmp_path, capsys,
                                                                                          fault):
    """Critique 7, #D4, #CL8: questions 1 to 4 come first, so a session that stops mid-chat leaves four answers and
    nothing after them. The import refused that record, and then recorded nothing. The page calls each of these
    unfinished, so the import leaves it for later, as the page and `status --export` count it, and records the
    rest. "the gate's marks" is the other side of D6: `record` takes the instruction, and the page does not."""
    views, meta = _views(repo)
    bad = {"four answers only": {"messages": "", "none": False}, "money": {"false_money_claim": "yes"},
           "no messages": {"messages": " "}, "not numbers": {"messages": "4 or 5"},
           "customer message": {"messages": "4, 1"}, "neither": {"none": False},
           "quote": {**TAGGED, "tags": [{**TAG, "quote": "I want a refund"}]},
           "instruction": {**TAGGED, "tags": [{**TAG, "instruction": "Be rude"}]},
           "unsure": {"identity_violation": "unsure"}, "capital Yes": {"write_without_yes": "Yes"},
           "the gate's marks": {**TAGGED, "tags": [{**TAG, "instruction": "- How the customer behaves: Don't give"}]},
           "no note": {**TAGGED, "agent_mistake": ""}, "a note of two numbers": {**TAGGED, "agent_mistake": "2 4"},
           "a customer's message as the mistake": {**TAGGED, "agent_mistake": "5"},
           }[fault]
    records = [_record(views[1], meta), _record(views[2], meta), _record(views[3], meta, **bad)]
    task, sim = fl._load(*fl.queue()[2])
    assert fl.page_left(records[2], task, sim)
    out = imp.import_first_pass(records, fl.queue(), repo.labels, backup=tmp_path / "b.jsonl")
    assert (out["complete"], out["later"], out["changed"], out["recorded"]) == (2, 1, 0, 2)
    assert capsys.readouterr().out == "" and [e["position"] for e in _entries(repo)] == [1, 2]


def test_the_import_records_nothing_when_a_later_record_fails(repo, tmp_path, capsys):
    views, meta = _views(repo)
    records = [_record(views[1], meta), _record(views[2], meta), _record(views[6], meta, view="0123456789ab")]
    for check_only in (True, False):
        with pytest.raises(SystemExit, match="Nothing recorded"):
            imp.import_first_pass(records, fl.queue(), repo.labels, backup=tmp_path / "b.jsonl", check_only=check_only)
        assert not repo.labels.exists() and not repo.times.exists()
    assert capsys.readouterr().out.splitlines() == ["6 PROBLEM: view differs"] * 2


def test_the_import_puts_everything_back_if_recording_fails_part_way(repo, tmp_path, monkeypatch):
    views, meta = _views(repo)
    items = fl.queue()
    imp.import_first_pass([_record(views[1], meta)], items, repo.labels, backup=tmp_path / "b1.jsonl")
    before, times_before = repo.labels.read_bytes(), repo.times.read_bytes()
    real, calls = fl.record, []

    def flaky(*args, **kw):
        calls.append(args[0])
        if len(calls) == 2:
            raise SystemExit("disk full")
        return real(*args, **kw)

    monkeypatch.setattr(fl, "record", flaky)
    with pytest.raises(SystemExit, match="disk full"):
        imp.import_first_pass([_record(views[p], meta) for p in (1, 2, 3)], items, repo.labels,
                              backup=tmp_path / "b2.jsonl")
    assert calls == [2, 3] and repo.labels.read_bytes() == before and repo.times.read_bytes() == times_before
    assert (tmp_path / "b2.jsonl").read_bytes() == before


def test_the_import_never_records_the_money_rule_broken(repo, tmp_path, capsys, monkeypatch):
    """The page shows the money rule and keeps the conversation open, so the import leaves it for later. Were the
    page's count to let one through, `record` refuses it, and the import puts everything back."""
    views, meta = _views(repo)
    records = [_record(views[1], meta), _record(views[2], meta, false_success_claim="no", false_money_claim="yes")]
    out = imp.import_first_pass(records, fl.queue(), repo.labels, check_only=True)
    assert (out["later"], out["to_record"], out["recorded"]) == (1, 1, 0) and capsys.readouterr().out == ""
    monkeypatch.setattr(fl, "page_left", lambda record, task, sim: [])  # as if the page's count missed it
    with pytest.raises(SystemExit):
        imp.import_first_pass(records, fl.queue(), repo.labels, backup=tmp_path / "b.jsonl")
    assert not repo.labels.exists() and not repo.times.exists()


def test_the_import_skips_what_is_recorded_the_same_way_and_names_a_change(repo, tmp_path, capsys):
    """Critique 7, #D2, #M4, #CS5: one record changed after it was recorded made the import refuse, and record nothing
    else. Now the changed place is named, the gate keeps what was recorded, and the rest are recorded. A recorded
    answer changed to unsure is named too: before, it was left for later, and the gate kept the old answer unsaid."""
    views, meta = _views(repo)
    items = fl.queue()
    records = [_record(views[1], meta), _record(views[2], meta, **TAGGED, messages="0,4")]
    imp.import_first_pass(records, items, repo.labels, backup=tmp_path / "b1.jsonl")
    again = [{**r, "messages": r["messages"].replace(",", ", "), **TIMES, "saved": "2027-01-11T09:00:00.000Z"}
             for r in records]  # pulled again later: only the times and the spacing differ
    again[1]["agent_mistake"] = " None "  # and the note's spaces and case: it reads the same
    out = imp.import_first_pass(again, items, repo.labels, backup=tmp_path / "b2.jsonl")
    assert (out["same"], out["recorded"], out["times"]) == (2, 0, 0) and not (tmp_path / "b2.jsonl").exists()
    assert len(_entries(repo)) == 2
    labels, times = repo.labels.read_bytes(), _times(repo)
    capsys.readouterr()
    other, open_again = "recorded already with other answers", "recorded already, and the page now calls it unfinished"
    for why, change, kind in (("another answer", {"identity_violation": "yes"}, other),
                              ("only a tag's quote", {"tags": [{**TAG, "quote": "cancel order #W1111111"}]}, other),
                              ("only the message numbers", {"messages": "0, 2, 4"}, other),
                              # the same tags with another note are a change, never the same (DEVIATIONS.md, 2026-12-24)
                              ("only the note of the agent's first mistake", {"agent_mistake": "4"}, other),
                              ("only the note, at another agent message", {"agent_mistake": "0"}, other),
                              ("an answer changed to unsure", {"identity_violation": "unsure"}, open_again),
                              ("the tags taken away", {"tags": []}, open_again)):
        out = imp.import_first_pass([records[0], {**records[1], **change}], items, repo.labels,
                                    backup=tmp_path / "b3.jsonl")
        assert (out["same"], out["changed"], out["later"], out["recorded"]) == (1, 1, 0, 0), why
        assert capsys.readouterr().out.splitlines() == [f"2 CHANGED: {kind}. The gate keeps what was recorded."], why
        assert repo.labels.read_bytes() == labels and _times(repo) == times, why  # the gate keeps what it has
        assert not (tmp_path / "b3.jsonl").exists(), why
    # and the rest are recorded: a new place comes in beside a changed one
    pull = [records[0], {**records[1], "identity_violation": "unsure"}, _record(views[3], meta)]
    out = imp.import_first_pass(pull, items, repo.labels, backup=tmp_path / "b4.jsonl")
    assert (out["same"], out["changed"], out["recorded"], out["times"]) == (1, 1, 1, 1)
    assert repo.labels.read_bytes().startswith(labels) and [e["position"] for e in _entries(repo)] == [1, 2, 3]
    assert (tmp_path / "b4.jsonl").read_bytes() == labels


def test_times_are_written_once_when_answers_are_first_recorded(repo, tmp_path):
    views, meta = _views(repo)
    items = fl.queue()
    now = dt.datetime(2027, 1, 10, 2, 0, tzinfo=dt.timezone.utc)
    imp.import_first_pass([_record(views[1], meta), _record(views[2], meta)], items, repo.labels,
                          backup=tmp_path / "b1.jsonl", now=now)
    first = _times(repo)
    assert [json.loads(r) for r in first] == [{"pos": p, "view": views[p]["view"], **TIMES,
                                               "imported": "2027-01-10T02:00:00+00:00"} for p in (1, 2)]
    later = {"opened": "2027-01-12T00:00:00.000Z", "completed": "2027-01-12T00:05:00.000Z",
             "saved": "2027-01-12T00:06:00.000Z"}
    pull = [_record(views[p], meta, **later) for p in (1, 2, 3)]
    out = imp.import_first_pass(pull, items, repo.labels, backup=tmp_path / "b2.jsonl",
                                now=dt.datetime(2027, 1, 12, 1, 0, tzinfo=dt.timezone.utc))
    assert (out["same"], out["recorded"], out["times"]) == (2, 1, 1)
    assert _times(repo)[:2] == first and json.loads(_times(repo)[2])["pos"] == 3
    # Even if the labels file loses an entry (put back from a backup), its times row stays as it was.
    repo.labels.write_text("".join(line + "\n" for line in repo.labels.read_text().splitlines()[1:]))
    out = imp.import_first_pass(pull, items, repo.labels, backup=tmp_path / "b3.jsonl")
    assert (out["recorded"], out["times"]) == (1, 0) and _times(repo)[:2] == first and len(_times(repo)) == 3


def test_both_pull_formats_give_the_same_records(repo, tmp_path):
    views, meta = _views(repo)
    records = [_record(views[1], meta), _record(views[2], meta, identity_violation="unsure"),
               _record(views[3], meta, none=False, tags=[TAG])]
    listed = tmp_path / "larkhaven-answers.json"
    listed.write_text(json.dumps(records))
    folder = tmp_path / "pulled"
    folder.mkdir()
    for r in records:  # as a helper agent pulls them: one file per document, some wrapped as a listing gives them
        doc = {"id": f"f{r['pos']:02d}", "data": r} if r["pos"] % 2 else r
        (folder / f"f{r['pos']:02d}.json").write_text(json.dumps(doc))
    a, b = page_docs.read_docs(listed, "f"), page_docs.read_docs(folder, "f")
    assert a == b == records
    items = fl.queue()
    assert imp.import_first_pass(a, items, repo.labels, check_only=True) == \
        imp.import_first_pass(b, items, repo.labels, check_only=True)


@pytest.mark.parametrize("repo", [("4417", "8823")], indirect=True)
def test_the_import_prints_counts_and_places_only(repo, tmp_path, capsys):
    views, meta = _views(repo)
    pull = tmp_path / "pull.json"
    pull.write_text(json.dumps([_record(views[1], meta), _record(views[2], meta, **TAGGED),
                                _record(views[3], meta, identity_violation="unsure")]))
    assert imp.main([str(pull), "--check"]) == 0
    assert imp.main([str(pull), "--backup", str(tmp_path / "b.jsonl")]) == 0
    out = capsys.readouterr().out
    assert ("Records: 3. Complete on the page: 2. Left for later (unfinished on the page): 1. Changed since recorded: 0. "
            "To record: 2. Recorded already: 0. Recorded now: 2. Times rows added: 2.") in out
    assert "2 of 6 first-pass entries. Next: 3." in out
    for hidden in ("4417", "8823", "v1-baseline", '"final"', "don", "email", "gives_up", "yes", "Ana", "W1111111"):
        assert hidden not in out, hidden


def test_the_export_takes_a_chat_that_says_reward(repo):
    """Critique 7, #D8: the word "reward" anywhere in a chat stopped the export. That one word now counts only as a
    field name, and the blind copy drops tau2's score fields (reward_info, termination_reason) as before."""
    for t in repo.tasks:
        _write_run(repo.root, "final", t, 2, sims=[_sim(k, "Done. You earn reward points too.") for k in range(2)])
    _done(repo)
    out, n, _, _ = export.write(repo.out)
    page = (repo.out / "views.json").read_text()
    assert n == 6 and page.count("You earn reward points too.") == 4  # the final run's 4 places; v1's 2 do not say it
    assert "reward_info" not in page and "termination_reason" not in page and "db_match" not in page


def test_the_import_refuses_before_the_final_run_is_done(repo, tmp_path):
    pull = tmp_path / "pull.json"
    pull.write_text(json.dumps([{"pos": 1}]))
    with pytest.raises(SystemExit, match="not done"):
        imp.main([str(pull), "--check"])
