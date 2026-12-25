# Launch checklist for the final run

Draft, Dec 18, 2026 (critique 7, #PL5 and #OC5). What to check before, during and after the final run, in one place. It changes no rule, and each line names where its reason is written. A line marked **Open** waits on a decision by Aakash.

## Before `v2`

- [ ] **Check the free limits again.** They were last checked on Nov 23, 2026 (`docs/limits.md`, line 3). `configs/free_models.yaml` is a run file, so a change to it after `v2` needs a row. Update it and `docs/limits.md` together.

## Before the launch

- [ ] **Run two chats first.** SPEC.md asks for "a 2-task dry run before every long launch" (section 8.1). A sealed run can't do one, so run two practice chats, one on each of two practice tasks, under a new run_id, with the two models of `configs/final.yaml`. It is the first real test of the Google error shapes that `gate.llm_patch` matches.
- [ ] **Run the canary.** `uv run python -m gate.canary` records the model versions Google says it served. **Open:** what a change would mean, and where the records go (critique 7, #OC4).
- [ ] **Plan on more than 53 hours.** The run is 80 chats, and the baseline took over 40 minutes a chat.
- [ ] **Keep the Mac awake.** No step does this yet, and v1 once sat idle for 33.5 hours while the Mac slept (`DEVIATIONS.md`, the 2026-12-04 note on v1's first pass). Start the run under `caffeinate -i`, as in `caffeinate -i uv run python -m gate.runner configs/final.yaml`. Keep the lid open, since a closed lid sleeps the Mac anyway, and charge it before a night away.

## During the run

- [ ] **Check the simulator's thinking after each start.** If LiteLLM can't download its model list at a start, the simulator's thinking setting is dropped with no error. **Open:** a start check in the runner, or a check by hand (critique 7, #OC1).
- [ ] **After a quota stop, rerun after midnight Pacific time.** That is when Gemini's daily quotas reset (`docs/limits.md`, last line), at 08:00 UTC in winter. Rerun the same command to resume.

## After the run

- [ ] **Run the canary again**, then compare the records: `uv run python -m gate.canary --compare`. **Open**, as above (critique 7, #OC4).
- [ ] **Commit the ledger before the scores.** The scores refuse unless `data/ledger.csv` and `configs/sealed.yaml` are exactly as committed (`DEVIATIONS.md`, 2026-12-18).
