# Label pages

The code of the phone pages Aakash labels and tags on, with the scripts that feed them and the scripts that bring the answers back. Their data never goes in the repo: no views, no pulled answers, no keys, emails, local paths, account IDs or page links.

## What is here

- `label_desk/`: the practice Label Desk. The 50 practice labels were given on it in phases 3 and 4, and they are locked now.
  - `index.html`: the page, as published.
  - `export.py`: writes the page's data, `views.json` and `meta.json`.
  - `import_answers.py`: checks pulled answers and records them with `gate.labels`.
- `sim_audit/`: the simulator audit page (PREREG.md section 8).
  - `index.html`: the page. "No sign" and "Remove" ask before they drop what a tag holds, and a quote starts empty (critique 3, D9). This fixed version is not published yet.
  - `export.py` and `import_tags.py`, as above, with `gate.sim_audit`. The export writes the first 20. If more than 2 of them are tagged, the other 10 v1 practice conversations (positions 21 to 30) are read too (DEVIATIONS.md, 2026-12-13): `export.py OUT_DIR --with-other-10` writes all 30. The first 20 views stay the same, so their saved tags still match.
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

## What the code keeps

- **Blind data.** Each export refuses a hidden run's name, a difficult-customer style or its text, a name of tau2's caller personas, and a score word. The lists come from the gate's code and tau2's pack.
- **The same view.** Each view carries the fingerprint of the text the gate shows (`gate.labels show`, `gate.sim_audit show`). An import refuses an answer given on any other view, or under other rules.
- **All or nothing.** If one document fails a check, nothing is recorded. A document recorded already the same way is skipped; one recorded differently is refused.
- **Counts only.** The imports print counts and places, never an answer, a quote, a run or a task.

Tests: `tests/test_label_pages.py`, on the v1 practice run and made-up page documents.
