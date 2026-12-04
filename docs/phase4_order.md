# Phase 4 order

The order of the last steps before the final run (SPEC.md section 12, phase 4; Dec 2 critique, #7). Each step starts only when the one before it is done. Written on Dec 4, 2026, before the fix check.

1. **Rules before any fix.** One round of fixes, and what a fix may draw on (`DEVIATIONS.md`, two rows dated 2026-12-04). Committed before any fix was written.
2. **The fix.** Five rules added to the agent's instructions in `src/gate/agent/`, logged in `docs/fix_log.md`. This is the last change to the agent: the agent in the fix check is the agent tagged `v2`.
3. **Before the fix check.** In the repo:
   - the runner repairs, each with its `DEVIATIONS.md` row, so the fix check runs on the code the final run will use;
   - the label order and the hold rule (`docs/labeling.md`);
   - this order.
   Then `uv run python -m gate.canary` records what both Google models answer, as a baseline for spotting a silent model update.
4. **The fix check.** `configs/fix-check.yaml`: the 30 practice tasks, 1 trial, seed 300. The seed is v1's, so every task keeps v1's simulated customer (decided by Aakash on Dec 4, 2026). A dry run first, then Aakash's go. The screen shows counts only.
5. **The hold.** No result from a labeled run (`persona-vague`, `persona-pushy`, `fix-check`) is shown to Aakash, not even a count, until he has labeled positions 16 to 50. Their files are committed after that.
6. **Checker and view edits.** Every change to the said-vs-did checker and to the label view is made before kappa, and never by tuning on a labeled conversation.
7. **Kappa, once.** The checker's and the judge's agreement with all 50 labels, computed one time. `data/labels/kappa.json` records the SHA-256 of `src/gate/said_vs_did.py`, and the final run is refused unless it matches the checker at `v2`.
8. **The rest before `v2`.**
   - The final scoring step (`gate.metrics final`), which fails closed.
   - The final-run label form.
   - `docs/simulator_tagging.md`.
   - Every rule Aakash still owes.
   - The fix check's largest agent request must be at most 14,400 tokens, 90% of Gemma's 16,000 a minute (phase 3 critique, m4).
9. **`v2`.** Tagged after the end-of-phase critique of a frozen copy, on Aakash's go. The final run is launched only on his go.
