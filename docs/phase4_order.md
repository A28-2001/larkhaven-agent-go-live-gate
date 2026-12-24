# Phase 4 order

The order of the last steps before the final run (SPEC.md section 12, phase 4; Dec 2 critique, #7). Written on Dec 4, 2026, before the fix check. Updated on Dec 5, 2026, after the end-of-phase-4 critique (critique 3, #PL3). Steps 8 and 9 updated on Dec 18, 2026 (critique 7, #PL3 and #PL5).

The steps are in the order their gates open. Work for a later step may be built early: five commits (`1983a59` to `469dadf`: owed rules, checker 0.3, the final scoring step and the final-run label form) landed while the fix check ran. A gate never opens early:
- no fix before its rules (step 1);
- no fix check before steps 2 and 3 are done;
- no result from a labeled run before the hold ends (step 5);
- no kappa before steps 5 and 6 are done;
- no `v2` before step 8 is done.

1. **Rules before any fix.** One round of fixes, and what a fix may draw on (`DEVIATIONS.md`, two rows dated 2026-12-04). Committed before any fix was written.
2. **The fix.** Five rules added to the agent's instructions in `src/gate/agent/`, logged in `docs/fix_log.md`. This is the last change to the agent: the agent in the fix check is the agent tagged `v2`.
3. **Before the fix check.** In the repo:
   - the runner repairs, each with its `DEVIATIONS.md` row, so the fix check runs on the code the final run will use;
   - the label order and the hold rule (`docs/labeling.md`);
   - this order.
   Then `uv run python -m gate.canary` records what both Google models answer, as a baseline for spotting a silent model update.
4. **The fix check.** `configs/fix-check.yaml`: the 30 practice tasks, 1 trial, seed 300. The seed is v1's, so every task keeps v1's simulated customer (decided by Aakash on Dec 4, 2026). A dry run first, then Aakash's go. The screen shows counts only.
5. **The hold.** No result from a labeled run (`persona-vague`, `persona-pushy`, `fix-check`) is shown to Aakash, not even a count, until Aakash has labeled positions 16 to 50. Their files are committed after that. The code holds every labeled run until all 50 practice labels are recorded (critique 3, #CS3 and #D5).
6. **Checker and view edits.** Every change to the said-vs-did checker and to the label view is made before kappa, and never by tuning on a labeled conversation. This includes checker 0.4 (critique 3, #M2 to #M5) and kappa's once-only check (#RS4). Then Aakash reads the checker's judgment calls in `docs/checker_rules.md`, on the checker kappa will use (moved here from step 8; critique 3, #PL3). They were shown to Aakash on Dec 8 and not answered (critique 7, #CL5). Two view edits came after kappa: the Dec 14 crash fix and the card's kind and last four (critique 7, #M1). The checker's verdicts never use the view, so kappa did not move.
7. **Kappa, once.** The checker's agreement with all 50 labels, computed one time, after the end-of-phase-4 critique and step 6, on Aakash's go. The judge's agreement with the same 50 labels was computed once too, before `v2`, and decides nothing in the gate (DEVIATIONS.md, 2026-12-14; `data/labels/judge_kappa.json`). `data/labels/kappa.json` records the SHA-256 of `src/gate/said_vs_did.py`, and the final run is refused unless it matches the checker at `v2`. It also records the SHA-256 of `data/labels/labels.jsonl`. Kappa refuses to run again once a `kappa.json` commit exists in any branch, tag or the reflog, and the scoring step checks both hashes at `v2` (critique 3, #RS4). The reflog is local and can expire, so the procedure is (critique 4, #R6):
   - Compute kappa, then commit `kappa.json` at once, before anyone reads the number.
   - Push that commit on Aakash's OK, still before anyone reads the number.
   - Only then show the number. A pushed `kappa.json` cannot be undone without a trace.
8. **The rest before `v2`.**
   - The final scoring step (`gate.metrics final`), which fails closed.
   - The final-run label form.
   - `docs/simulator_tagging.md`.
   - Every rule Aakash still owes, except the read of the checker calls, which is in step 6.
   - The simulator audit (PREREG.md section 8, `gate.sim_audit`), the tagging rules' one dry run on practice conversations. It records the rules' fingerprint, so it comes after any change to the tagging rules (critique 7, #PL3).
   - The fix check's largest agent request must be at most 14,400 tokens, 90% of Gemma's 16,000 a minute (phase 3 critique, m4).
9. **`v2`.** Tagged after the end-of-phase critique of a frozen copy, on Aakash's go. The final run is launched only on Aakash's go. Before the launch, go through `docs/launch_checklist.md` (critique 7, #PL5).
