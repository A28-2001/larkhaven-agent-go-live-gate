# Label pages

The code of the phone pages Aakash labels and tags on, with the scripts that feed them and the scripts that bring the answers back. Their data never goes in the repo: no views, no pulled answers, no keys, emails, local paths, account IDs or page links.

## What is here

- `label_desk/`: the practice Label Desk. The 50 practice labels were given on it in phases 3 and 4, and they are locked now.
  - `index.html`: the page, as published.
  - `export.py`: writes the page's data, `views.json` and `meta.json`.
  - `import_answers.py`: checks pulled answers and records them with `gate.labels`.
- `sim_audit/`: the simulator audit page (PREREG.md section 8).
  - `index.html`: the page. "No sign" and "Remove" ask before they drop what a tag holds, and a quote starts empty (critique 3, D9). Tagging waits until the saved tags load, as on the final page (critique 7, D5). This fixed version is not published yet.
  - `export.py` and `import_tags.py`, as above, with `gate.sim_audit`. The export writes the first 20. If more than 2 of them count as tagged, the other 10 v1 practice conversations (positions 21 to 30) are read too (DEVIATIONS.md, 2026-12-13): `export.py OUT_DIR --with-other-10` writes all 30. The first 20 views stay the same, so their saved tags still match. The audit counts each conversation as a failed one counts: with the agent's first mistake noted as "none", any tag, and with a message number, a tag at a customer message before it (DEVIATIONS.md, 2026-12-24).
- `final/`: the page for the first pass over the 120 sealed conversations (docs/labeling.md, "The final run"). Not published yet.
  - `index.html`: the page. The answers come after the database changes, tool results show in full, and questions 1 to 4 each take yes, no or unsure, with "Clear". It asks before it drops what a tag holds. A change saved on another device replaces what the page shows, unless a change here is not saved yet: then the page stops saving that conversation and asks for a reload (critique 7, D1). A failed save is tried again by itself, the header counts the ones not saved, and the download keeps working if the connection fails (D3).
  - `export.py`: writes `views.json` and `meta.json` from a blind copy of each sealed task file, made by an allow list (D6). It refuses before the final run is done.
  - `import_first_pass.py`: checks the page's records and records them with `gate.final_labels record`.
- `blind_guard.py`: the check each export runs before it writes a file.
- `page_docs.py`: reads pulled page documents.

## The steps

1. **Export** into OUT_DIR, a folder outside the repo. The script refuses a folder inside it.

   `uv run python tools/label_pages/sim_audit/export.py OUT_DIR`

2. **Publish** `index.html` with `views.json` and `meta.json` as a private page. The page saves each answer in its own database, one document per conversation (`labels` or `audit`).
3. **Pull** the documents after every session, into a folder of one JSON file per document or into one JSON file. For practice labels 16 to 50, a helper agent listed them and a script took them from its transcript, so the answers never passed through the checker builder's context. That script is not here: it read a local agent transcript and held the page's ID.
4. **Check, then record.** An answer counts only once it is recorded.

   `uv run python tools/label_pages/sim_audit/import_tags.py PULL --check`

   `uv run python tools/label_pages/sim_audit/import_tags.py PULL --backup BACKUP_FILE`

## The final-run page

The same steps, with these differences.

1. **Export** once the final run is done. It writes the 120 places in the order `gate.final_labels` gives, each with the fingerprint of the view `gate.final_labels show` writes, and the fingerprints of the rubric-final block and the tagging rules (43a8da6eac50 and 29c490d53d1c today).

   `uv run python tools/label_pages/final/export.py OUT_DIR`

2. **Publish** with two capabilities and nothing else: `db`, one document per conversation in `answers` (f01 to f120), and `downloads`, for the "Download my answers" button.
3. **Answer.** A conversation is complete when questions 1 to 4 are yes or no, question 5 has message numbers or "none", and it has tags or "no sign". With tags, it also needs the agent's first mistake: the number of an agent message or tool call, or "none" (DEVIATIONS.md, 2026-12-24). Pressing "No sign" or removing the last tag drops the note. Unsure is never recorded. A yes to question 2 with a no to question 1 shows the money rule, and the conversation stays open until you change an answer: the page never changes one itself.
4. **Bring the answers back** after every session. "Download my answers" saves one JSON list of the page's records. Where a view cannot download, the page says so and hides the button, and a helper agent pulls the documents instead, as in step 3 of "The steps". Both kinds of pull give the same records.
5. **Check, then record.** `status --export` counts the conversations the page calls complete and not recorded yet, and shows the hours left. A record the page calls unfinished is left for later and counted. A place recorded already that the page now shows otherwise (other answers, another note of the agent's first mistake, or unfinished again, as after a change to unsure) is named as changed and not recorded again: the gate keeps what was recorded, and the rest are recorded. Any other problem, such as a view that differs, stops the import before it records anything.

   `uv run python -m gate.final_labels status --export PULL`

   `uv run python tools/label_pages/final/import_first_pass.py PULL --check`

   `uv run python tools/label_pages/final/import_first_pass.py PULL --backup BACKUP_FILE`

**For now** (critique 7, D1, D2 and CS4), keep to these rules even with the fixes above:

- Answer on one device at a time. When you pick up another device, reload the page there first.
- Press "Download my answers" only on a page you just reloaded.
- Don't open, diff or commit `data/labels/final_labels.jsonl` until all 120 are recorded: each line names its place's run and task. Back up with "Download my answers" instead.

**Second looks** are in the terminal, once the first pass is pushed and the checker has run. `disagreements` lists each place and question still owed one. `second` checks the place, question, answer and clause first, then asks for the sentence: paste it on one line at the prompt and press Enter. The sentence is not an argument, because the shell changes it. QUESTION is a question's name as `disagreements` gives it, and CLAUSE names the PREREG.md or docs/checker_rules.md clause you relied on.

   `uv run python -m gate.final_labels disagreements`

   `uv run python -m gate.final_labels second POSITION --question QUESTION --answer yes --clause "CLAUSE"`

**The times.** For each conversation the page keeps three times, in UTC from the phone: first opened, first complete and last saved. When the import first records a conversation's answers, it adds a row to `data/labels/final_times.jsonl`: the place, the view fingerprint, the three times and the import's UTC. A later pull never changes a row. The times are for the memo only: no file under `src/gate/` names that file, and `final_labels.jsonl` keeps the fields `record` writes.

## What the code keeps

- **Blind data.** Each export refuses a hidden run's name, a difficult-customer style or its text, a name of tau2's caller personas, and a score word. A customer's "reward" in a chat is fine, so that one word alone is refused only as a field name. "reward_info" and the other score words are refused anywhere (critique 7, D8). The lists come from the gate's code and tau2's pack.
- **The same view.** Each view carries the fingerprint of the text the gate shows (`gate.labels show`, `gate.sim_audit show`, `gate.final_labels show`). An import refuses an answer given on any other view, or under other rules.
- **All or nothing.** If one document fails a check, nothing is recorded. A document recorded already the same way, its note of the agent's first mistake included, is skipped; one recorded differently is refused. The final-run import names a changed place instead and records the rest (critique 7, D2).
- **Counts only.** The imports print counts and places, never an answer, a quote, a run or a task.

Tests: `tests/test_label_pages.py` and `tests/test_final_page.py`, on the v1 practice run, made-up runs and made-up page documents.
