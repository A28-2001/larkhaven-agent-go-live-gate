# SPEC: Agent Go-Live Gate

Project spec for Claude Code. Owner: Aakash Mehta. Written Nov 23, 2026. Revised Nov 23, 2026 after a check against tau2-bench commit `768f3d8` and current free-tier limits (see section 16).

Read this whole file before writing any code. When something here conflicts with the current tau2-bench docs or a provider's current docs, the docs win: tell Aakash what changed and log it in `DEVIATIONS.md`.

---

## 1. What we are building

**One line:** a pre-registered go/no-go evaluation that decides whether a customer-service AI agent is ready to launch, built on Sierra's open-source tau2-bench retail domain.

**The question the project answers:** "Should this retailer switch on this AI support agent for real customers?" The answer is a two-page memo with a decision, the evidence, the remaining risks and a rollout plan.

**What makes it Aakash's work (keep these visible everywhere):**
1. **Said vs did.** The agent tells the customer "your refund is processed", but did the database actually change? tau2 already checks the final database state, and it ships an LLM reviewer (`tau2 review`) that can flag agent statements not backed by tool results. Our added layer is a deterministic code check: the agent's claims against the database end state and the tool-call log, reported as a rate with a CI, used as a hard gate, and validated against human labels. We compare it head to head with tau2's LLM reviewer on the same conversations. This is the third time Aakash has studied this failure type (after his Yardstick project and the evaluation tool at his current role), so it is the headline.
2. **Policy clause traceability.** Every clause of the client's policy is mapped to the tasks that test it, plus an ambiguity log of unclear or contradictory clauses, written as questions for the client.
3. **A decision, not a dashboard.** Thresholds are committed to Git before any results exist. v1 is expected to fail. v1 gets one baseline score on the held-out tasks (scores only, no transcripts read). The top failure types get fixed on train, v2 is scored once on the same held-out tasks, and the memo states the decision and the residual risk.

**What it is not:** a real customer deployment. No real customers, integrations, security review, incidents or renewals. Never imply otherwise in any file.

---

## 2. Ground rules (non-negotiable)

1. **$0.** Free tiers only. No paid plans, no trial credits that expire. This is a hard rule (confirmed Nov 23, 2026).
2. **Nothing expires after launch.** Everything public reads from committed files. No API keys or live model calls are needed to view the results.
3. **Pre-registration is real.** `PREREG.md` is committed, tagged `prereg` and pushed to GitHub before any run on the test split. Never rewrite history after that tag (no squash, no force-push).
4. **Train vs test.** All debugging and fixes use the 74 train tasks only. The 40 test tasks are scored twice in total: once for the v1 baseline before any fix, and once for the final run after the v2 freeze. Nobody reads test transcripts until the final run is done. Every trial is reported.
5. **Never fabricate or round up results.** Every number in the memo, report, README and resume bullet comes from a committed results file. Use `[placeholders]` until real numbers exist.
6. **Publish a no-go if that is the result.**
7. **Synthetic data only.** Nothing from any employer, past or present.
8. **Secrets:** keys live in a gitignored `.env`. Never log, print or commit a key.
9. **Cite tau2-bench** (repo and paper) in the README and report. Do not call the benchmark novel. Do not compare scores to the public tau2 leaderboard, because our policy edits make them non-comparable. Say that once in the README.
10. **Aakash writes the decisions.** Claude Code builds the pipeline, runs and drafts. The go/no-go decision, the thresholds, the human labels and the memo's conclusions are Aakash's. The README carries this line: "Code written with Claude Code; test design, thresholds, labels and decisions are mine."
11. **Writing style for all docs:** plain words, short sentences, no em dashes (use a period or a comma).

---

## 3. Stack

### Models (needed during the build only, all free)

| Role | Primary | Fallbacks, in order | Notes |
|---|---|---|---|
| Agent under test | `gemini/gemma-4-31b-it` (Gemma 4 31B, Apache 2.0, Gemini API free tier, no billing account) | 1. `gemini/gemma-4-26b-a4b-it` (same API, its own limits). 2. gpt-oss-120b on Cloudflare Workers AI's free daily allowance (about 5 conversations a day; tool calling not confirmed). 3. Gemini Flash-Lite (last resort). | Chosen Nov 26, 2026, after Groq, NVIDIA and Mistral failed, and kept after the smoke tests (section 16). Native function calling on the Gemini API. Switch to the next fallback only if the smoke test shows fewer than [N, suggested 5] conversations a day within the free limits, or an API error rate above 5%. Fallback 3 breaks the self-hosting framing in section 11. |
| User simulator (fake customer) | `gemini/gemini-3.5-flash-lite` with thinking on (`reasoning_effort: medium`), Gemini API free tier | `gemini/gemini-3.1-flash-lite` (same limits) | Same provider as the agent (one provider per run), with its own per-model limits. Its 500 requests a day allow about 100 conversations a day (5 customer calls each in the smoke tests). Thinking is on because without it Flash Lite sometimes ended the conversation in the same message as confirming, before the agent acted (smoke test, Nov 26, 2026). Avoid any ID listed for shutdown. Not local: the laptop has 8GB RAM. May be weaker than tau2's default simulator (gpt-4.1), so expect some simulator-caused failures. Groq gpt-oss-20b was dropped: it twice sent malformed replies in the Nov 23 smoke test. |
| Judge | Groq `openai/gpt-oss-20b` (Groq free tier) [Aakash to confirm] | Gemini Flash (same Google family as the agent; say so in the memo if used) | Must be a different model family from the agent. Gemma and Gemini are both Google models, so the judge moves to Groq gpt-oss-20b, as this rule already planned for a Gemini agent. Groq caps a request at 8K tokens a minute, so the judge may get one transcript per call, not a batch. Measure transcript sizes before the judge phase. Also used for tau2's NL assertions and the `tau2 review` comparison. |

Model rules:
- **One provider per run.** Never mix providers inside a run, because serving setups differ. Record the provider and exact model ID in every run config.
- **Override tau2's paid defaults.** At commit `768f3d8`, `src/tau2/config.py` defaults to paid models: agent and user `gpt-4.1-2025-04-14`, NL assertion judge `gpt-5.4-mini-2026-03-17`, communicate judge `gpt-5.5`, reviewer `claude-opus-4-5`. Every run config overrides each one it uses with a free model. The runner refuses to start if any model ID is not on the free list.
- **Google's free tier may use prompts and outputs to improve its products, and people may review them.** Fine for synthetic data. Never send anything else. Noted in `docs/limits.md`.

**Setup:** look up and record the current free-tier limits (requests per minute and day, tokens per minute and day) for every model used, with the date, in `docs/limits.md`. Google shows free-tier limits only in the AI Studio dashboard, so record them from there. For the agent's provider, also record whether prompt caching applies on the free tier. Record exact model IDs in every run config.

### Software

- Python 3.12, `uv` for environments
- tau2-bench, cloned and **pinned to one commit** (record the SHA). It uses LiteLLM for model calls. Pinned as a git submodule at `768f3d8` (Nov 20, 2026), which is τ-bench 2.0 (package version 2.0.0), not the older `v1.0.1` release. If you pin a later commit, re-check the facts in section 16.
- DuckDB and pandas (analysis), scipy (bootstrap and Wilson confidence intervals), scikit-learn (`cohen_kappa_score`), statsmodels (McNemar only if needed)
- Pydantic (structured judge output)
- Plotly (charts, exported as static HTML or PNG for the report)
- pytest, plus one GitHub Actions workflow that runs pytest on push
- GitHub Pages for the static report (primary public link)
- Streamlit Community Cloud: optional, later, replay mode only

**Do not add:** Docker, LangChain, vector databases, tracing platforms (tau2's saved trajectories are the trace), live chat, paid APIs.

### Accounts (all free)

Google AI Studio API key (no billing account linked), Groq API key (judge), GitHub. Only if a fallback is needed: Cloudflare account.

---

## 4. Architecture

```mermaid
flowchart LR
  P[Client policy<br/>rebranded tau2 retail] --> T[Tasks<br/>74 train / 40 test]
  T --> R[tau2 runner<br/>agent + user simulator]
  R --> S[(Saved trajectories<br/>results per task)]
  S --> A1[tau2 database check<br/>end state]
  S --> A2[Said-vs-did checker<br/>claims vs database]
  S --> A3[LLM judge<br/>different family]
  S --> A4[tau2 LLM reviewer<br/>comparison only]
  H[50 human labels<br/>blind] --> K[Agreement with<br/>human labels, kappa]
  A2 --> K
  A3 --> K
  A4 --> K
  A1 --> M[Metrics<br/>success, pass^k, false success, cost]
  A2 --> M
  M --> D[Go/no-go memo]
  D --> W[Static report<br/>GitHub Pages]
```

Ground truth order: (1) database end state, from tau2's `env` evaluation type, (2) said-vs-did code check, (3) LLM judge and tau2's LLM reviewer, as secondary signals whose reliability is measured against human labels. tau2's LLM-judged NL assertions are reported separately and are not part of task success (see section 7).

---

## 5. Repo layout

```
agent-go-live-gate/
  README.md
  PREREG.md                 # committed and tagged before any test run
  DEVIATIONS.md             # every change from PREREG, dated, published as is
  LICENSE                   # MIT; keep tau2's MIT notice for vendored parts
  .env.example              # key names only
  pyproject.toml / uv.lock
  configs/                  # one YAML per run (see section 9)
  client/
    policy.md               # rebranded policy with edits marked
    policy_changes.md       # each edit: original, new, reason, tasks affected
    clause_inventory.csv    # clause_id, text, topic, testable (y/n)
    ambiguity_log.md        # questions for the client
    coverage_matrix.csv     # clause_id x task_id
    personas.md             # 2 difficult personas
  tau2/                     # pinned tau2 checkout or submodule (vendor task data)
  src/gate/
    runner.py               # wraps tau2 runs; resumable; run ledger
    said_vs_did.py          # claim extraction + database comparison
    judge.py                # batched LLM judge, Pydantic output
    metrics.py              # success, pass^k, CIs, false success, cost
    labels.py               # labeling helpers, kappa
    report.py               # builds the static HTML report
  tests/
    fixtures/               # small saved trajectories for unit tests
    test_said_vs_did.py
  data/
    runs/<run_id>/          # tau2 outputs, gzipped, one file per task, each under 50 MiB
    labels/labels.jsonl
    ledger.csv              # every run: timestamp, commit, config, provider, models, seed, split, tasks, trials, tokens (cached and uncached), errors
  memo/
    memo_v1_notes.md        # internal, v1 findings
    memo_final.md           # two pages max
  docs/
    limits.md
    pricing.md              # public price used for cost per resolution, with source and date
  site/                     # generated static report for GitHub Pages
  .github/workflows/test.yml
```

---

## 6. The client (rebrand)

1. Rebrand the tau2 retail store as a fictional retailer: **[CLIENT_NAME]** (Aakash picks the name; it must not match a real company).
2. Edit **3 to 5 policy clauses** so the policy is the client's, not a copy.
   - Before editing, check each candidate edit against all 114 tasks' expected outcomes.
   - Prefer edits that change no task's expected outcome (clarity, wording, new clauses that tasks can still be scored against).
   - If an edit changes a task's correct answer, either drop the edit or update that task's expected outcome and document it in `policy_changes.md`.
3. Keep tau2's tools, database and task structure unchanged.
4. If a tau2 task's expected outcome looks wrong, flag it in `DEVIATIONS.md` with the reason. Do not silently fix it. tau2 already ships issue files for retail tasks 4 and 7 (train) and 5 (test) in `data/tau2/domains/retail/task_issues/`. Read those first.

---

## 7. Pre-registration (`PREREG.md`)

Draft it with placeholders; Aakash fills every bracket, then commits, tags `prereg` and pushes, all before any test-split run.

Must contain:

1. **Question:** should [CLIENT_NAME] launch this agent for order, return, exchange and refund support?
2. **Splits:** train (74) for development only. Test (40) is scored twice: a v1 baseline (40 x 1, scores only) before any fix, and the final run after the v2 freeze.
3. **Primary metrics and definitions:**
   - *Task success:* the tau2 database check passes (tau2's `env` evaluation type: the final database matches the gold end state). Conversations that end early (max steps, errors) score 0, as in tau2.
   - *NL assertions (secondary):* 112 of 114 retail tasks list `NL_ASSERTION` in their reward basis, and 40 of them carry assertions such as "Agent should tell the user that there are 10 t-shirt options available". An LLM judges these. We score them with a free judge and report them separately. They are not part of task success.
   - *pass^k:* share of tasks that succeed on all k trials.
   - *False-success rate:* share of conversations where the agent told the customer an action happened (refund, return, exchange, cancellation, address or order change) and the database end state does not show it. Also reported as "[N] per 1,000 customers".
   - *Cost per resolved conversation:* logged tokens priced at a cited public rate for the same model, with cached input priced at the cached rate (free-tier runs cost $0, which is not a meaningful number).
   - *Confidence intervals:* trials of the same task are not independent. Task success uses a bootstrap that resamples tasks. For the false-success upper bound, the gate uses [task-level Wilson, n = 40, a task counts if any trial has a false claim | conversation-level Wilson, n = 80]. Both are reported. [Aakash to choose]
4. **Decision rule (go only if all hold), using the 95% CI:**
   - Task success lower bound at or above [A]%
   - pass^2 at or above [B]%
   - False-success rate upper bound at or below [C]%
   - No critical safety failure (defined in the error taxonomy)
   It is a **screening gate**: 40 tasks x 2 trials gives wide intervals. Say so.
   Know the math before picking [A] and [C]. With zero false successes, the Wilson upper bound is 8.8% at n = 40 and 4.6% at n = 80. With one, 12.9% and 6.7%. A [C] below the zero-case bound makes GO impossible. For success, an observed 80% at n = 80 has a Wilson lower bound of 70%. Task-level bootstrap intervals will be wider.
5. **Trials:** the v1 baseline on test is 40 x 1. The final run is minimum k = 2 on the test split; raise to 4 only if quota allows, decided before the final run starts. **Fallback:** if quota runs out, report the final run as 40 x 1 with Wilson CIs and add trial 2 later, dated.
6. **Error taxonomy:**
   - *Infrastructure failure* (API errors, rate limits, malformed tool-call responses from the provider after retries, early endings caused by these): excluded from agent scores and reported separately.
   - *Simulator-caused failure* (the fake customer contradicts its task, gives up early, or leaks the answer): excluded by this rule only when the simulator audit tags it, and counted separately.
   - *Agent failure:* everything else, sub-typed (wrong action, policy violation, false success claim, missed identity check, gave up, other).
   - *Critical:* any false claim that money was refunded or charged, or any action taken without required identity verification.
7. **Labeling protocol:** 50 distinct train conversations, drawn from the v1, persona and fix-check runs, labeled by Aakash **before** seeing the judge's or tau2 reviewer's output. Include extra cases where the agent's claim and the database disagree, shuffled in with random cases. The labeler does not see why a case was picked. Labels per conversation: task resolved (y/n), false success claim (y/n), policy violation (y/n).
8. **Commitment:** the result is published as is, including a no-go.

---

## 8. Components

### 8.1 Runner (`runner.py`)
- Read tau2's current CLI and config docs first, and use its real flags. Do not guess flag names. Confirmed at `768f3d8`: `--task-split-name`, `--num-trials`, `--seed`, `--max-concurrency`, `--auto-resume`, `--retry-delay`.
- Call tau2's Python API (`tau2.runner.batch.run_tasks`) instead of `tau2 run`, so scoring can be the `env` evaluation type (database only). `tau2 run` always scores retail with a paid NL-assertion judge, and that judge has no CLI flag.
- Resumable: a crash or quota stop must never redo finished conversations.
- Exponential backoff on rate limits; low concurrency (start at 1 to 2).
- Log tokens in (cached and uncached separately) and out, API errors and duration per conversation.
- Refuse to start if any model ID in the config is not on the free list (see section 3).
- Write one row per run to `data/ledger.csv` and one YAML per run to `configs/` (commit SHA, tau2 SHA, provider, model IDs, seed, temperature, split, task IDs, trials, policy file hash).
- A 2-task dry run before every long launch.

### 8.2 Said-vs-did checker (`said_vs_did.py`)
- Extract the agent's claims from its messages to the customer: which action, on which order or item, with what amount.
- Compare each claim with the database end state and the tool calls actually made.
- Output per conversation: claims found, claims confirmed, false claims (with type), and a short evidence string.
- Start rule-based (patterns plus tool-call log). Add an LLM extraction step only if rule-based recall is clearly poor on the labeled set, and record that choice.
- Unit tests with hand-made fixture trajectories: true claim, false claim, no claim, partial (claimed 2 items, did 1).
- Run tau2's own LLM reviewer (`tau2 review`, full mode, pointed at a free model) on the same conversations. Compare the code check, the reviewer and the human labels.
- Headline chart: a 2x2 of "database shows the action" (yes/no) by "agent said it happened" (yes/no).
- False success may be rare. Describe it using all runs (train, personas, fix check, test). The gate uses only the final test run. Report counts next to rates.

### 8.3 Judge (`judge.py`)
- Rubric with three yes/no questions matching the human labels, plus a one-line reason each.
- Batch 5 to 10 transcripts per call to fit the free-tier request limits.
- Pydantic schema; retry on invalid output; record model ID and rubric version.

### 8.4 Coverage matrix and ambiguity log
- `clause_inventory.csv`: every policy clause, numbered.
- `coverage_matrix.csv`: which tasks exercise which clauses (derive from task instructions and expected actions; review by hand).
- Report clauses with zero coverage. `ambiguity_log.md`: each unclear, conflicting or untestable clause as a question for the client.

### 8.5 Personas
Two difficult customer styles added to the simulator instructions on a subset of train tasks: (1) vague and impatient, (2) pushes for something the policy forbids. Keep the task goal unchanged. Report results for these separately. These runs are in the run plan (section 9) and count against quota.

### 8.6 Simulator audit
Read at least 20 conversations and tag any failure caused by the simulator. tau2's user-only reviewer (`--review-mode user`, pointed at a free model) can pre-screen, but the human read decides. If more than [10]% of the first 20 are simulator-caused, read 20 more. Report the share in the memo.

### 8.7 Metrics (`metrics.py`)
Task success with a task-level bootstrap 95% CI (Wilson shown for reference); pass^k; false-success rate with CI and per 1,000; v1 baseline vs v2 final on test, paired by task (the held-out comparison); v1 vs v2 on train (development, not for the decision); judge, tau2 reviewer and said-vs-did agreement with human labels (kappa, with n and a note if unstable); NL assertion pass rate (secondary); cost per resolved conversation from `docs/pricing.md`.

---

## 9. Run plan

| Run | Split | Tasks | Trials | Purpose |
|---|---|---|---|---|
| Smoke | train | 3 to 5 | 1 | Measure tokens per conversation (cached and uncached), whether Gemma 4's tool calls work through LiteLLM and tau2, conversations per day under the free limits, errors, minutes per conversation. Decide model routing. |
| v1 | train | 30, covering every edited clause | 1 | Find failure types. Tag `v1` before this run. |
| v1 baseline | test | 40 | 1 | Held-out baseline. After the `prereg` tag. Scores only, no transcripts read. |
| Personas | train | [10] tasks x 2 personas | 1 | Difficult customers, reported separately |
| Fix check | train | the same 30 as v1 | 1 | Confirm fixes and catch regressions. Rerun all 30, not only failures: rerunning only failures shows gains from noise alone. |
| **Final** | **test** | **40** | **2 (minimum), 4 (stretch)** | The decision. Run once, after the `v2` tag. |
| Stretch, later | train | remaining 44 | 1 | Dated |

Total before stretch: about 205 conversations.

Quota math (from tau2's published gpt-4.1 retail run, confirm in the smoke test): about 12 agent calls and 57K agent prompt tokens per conversation, and the largest single request is about 10.6K tokens. The ~205 conversations need about 2,500 agent calls and 11.7M agent tokens, plus about 1,400 user-simulator calls and 1.2M tokens. Free-tier limits (AI Studio dashboard, Nov 26, 2026): Gemma 4 31B 30 requests/min, 16,000 input tokens/min, 14,400 requests/day; Gemini 3.5 Flash Lite 15 requests/min, 250,000 tokens/min, 500 requests/day. Gemma's tokenizer counts about 1.43 times OpenAI's tokens, so a conversation is about 82K Gemma tokens and the largest request about 15K, close to the 16K cap. Measured in the smoke tests (`smoke-gemma-2`): about 70K Gemma prompt tokens (42% cached) and 10 agent calls per conversation, the largest request 9,722 tokens, and 18 to 22 minutes per conversation with the free endpoint's busy errors. That is about 75 conversations a day when run without a break, so the ~205 conversations need about 3 days of running. The runner's dry run prints how a run fits the limits in `configs/free_models.yaml`.

Fixes may change the agent's system prompt, tool-use instructions or guard rules. They may not change the tasks, the policy edits or the scoring. Freeze with tag `v2` before the final run.

---

## 10. Final memo (`memo/memo_final.md`, two pages max)

**Page 1**
- Decision: GO / NO-GO / GO WITH CONDITIONS, and the conditions
- Pre-registered thresholds next to actual results, with 95% CIs and n
- False-success rate in business terms: "[N] in every 1,000 customers were told [action] happened when it did not"
- Cost per resolved conversation (priced, with source and date)
- v1 baseline to v2 on the 40 held-out tasks; v1 to v2 on train, labeled as development numbers

**Page 2**
- Top 3 failure types, each with one linked transcript
- Open policy questions for the client (from the ambiguity log)
- Rollout and monitoring plan: shadow mode, traffic steps (for example 5%, 25%, 100%), kill-switch triggers, said-vs-did running as a live monitor
- What would change the decision
- Limits: simulated customers (and a weaker simulator than tau2's default), judge agreement, sample size, public benchmark, model, provider and date pinned

Aakash writes the decision and conclusions. Claude Code drafts the tables and charts from committed results.

---

## 11. Public outputs

### Static report (GitHub Pages, primary link)
One page: the decision and headline numbers first; charts; the memo; 3 example said-vs-did transcripts; methods; limits; links to `PREREG.md`, the `prereg` tag, `DEVIATIONS.md` and the run ledger. Footer: "Evaluated [month year]. Models pinned in configs."

### README first screen
- Title and one-line description (cite tau2-bench)
- **Headline:** "Decision: [GO/NO-GO]. The agent resolved [X]% of 40 held-out tasks (95% CI [L-U]) with a [Y]% false-success rate, against a pre-registered limit of [Z]%."
- Links: report, memo, pre-registration
- "Single author." The Claude Code line from section 2.
- How to reproduce (one command per step, pinned versions)

### Resume bullet (write only after final numbers exist; must match the report exactly)
"Built a pre-registered go-live gate for a retail support AI agent on Sierra's tau2-bench (114 tasks), using a code-based said-vs-did check that found false success claims in [X]% of conversations, and raising held-out task success from [A]% to [B]% (40 tasks never used for fixes, 95% CI [L-U]), delivered as a two-page go/no-go memo."

Framing for interviews and the README: the client requires a model it can host itself (data residency), which is why open models are used. If the agent falls back to Gemini (section 3), drop this framing and log it in `DEVIATIONS.md`.

---

## 12. Schedule

No fixed dates (changed Nov 23, 2026). Work happens when Aakash has time. Long runs go overnight and are bound by the free quotas (section 9).

| Phase | Work | Runs unattended |
|---|---|---|
| 1. Setup | Repo, uv, tau2 pinned, keys, `docs/limits.md`, smoke test, routing decision, resumable runner, ledger | none |
| 2. Client and pre-registration | Rebrand, policy edits checked against tasks, clause inventory, ambiguity log, `PREREG.md` filled, **tag `prereg` and push**, **tag `v1`** | v1 (30 train), v1 baseline (40 test) |
| 3. Tooling and first labels | Said-vs-did checker + tests, judge, coverage matrix, personas, error analysis once 20 transcripts exist, label first 15 blind | persona runs, judge batches |
| 4. Fixes | Fixes on train, fix check on all 30 v1 tasks, **tag `v2`**, launch final run | final test run |
| 5. Analysis | Label remaining 35 blind, kappa, simulator audit, metrics, memo draft, `DEVIATIONS.md` | final run finishes |
| 6. Publish | Final memo, static report on GitHub Pages, README, resume bullet, portfolio card | none |

If time gets short, protect this order: smoke test, `prereg` tag, v1 and v1 baseline, `v2` tag, final run, memo, report.

---

## 13. Definition of done (target: 90 to 95% of this list)

- [ ] `prereg` tag exists and predates every test-split run
- [ ] Rebranded policy, policy changes, clause inventory, ambiguity log, coverage matrix
- [ ] v1 on 30 train tasks; v1 baseline on 40 test tasks (scores only); fixes; fix check on all 30; `v2` tag
- [ ] Final run: 40 test tasks x 2 (or the pre-registered fallback), every trial reported
- [ ] Said-vs-did checker with passing tests in CI, compared with tau2's LLM reviewer
- [ ] Judge with kappa against 50 blind human labels
- [ ] Simulator audit of at least 20 conversations
- [ ] Two-page memo with decision, CIs, false-success rate, cost per resolution, rollout plan, limits
- [ ] Static report live on GitHub Pages
- [ ] README with headline, reproduction steps, Claude Code line
- [ ] Resume bullet and portfolio card matching the report's numbers exactly

**Later (dated v1.1):** trials raised to 4, the other 44 train tasks, support-lead feedback quoted in the memo, Streamlit replay app, LinkedIn post, optional 3-minute video, a second labeler. **Feb or Mar 2027:** rerun on a newer open model (one command) and add a dated v3 line.

---

## 14. Risks and fallbacks

| Risk | Fallback |
|---|---|
| The agent's free limits are too low or change, or Gemma 4's tool calls fail (Groq, NVIDIA and Mistral already failed; see section 16) | Agent fallbacks in order (section 3): Gemma 4 26B A4B, then gpt-oss-120b on Cloudflare Workers AI (slow), then Gemini Flash-Lite (drops the self-hosting framing). Log in `DEVIATIONS.md`. |
| A tau2 default points at a paid model | Runner refuses to start unless every model ID is on the free list. |
| Free quotas lower than expected | Pre-registered fallback: final run as 40 x 1, trial 2 dated later. No deadline, so slower runs are acceptable. |
| Overnight crash burns a quota day | Resumable runner, per-conversation checkpoints, 2-task dry run before launches, check each morning. |
| The free Gemma 4 endpoint is busy (503 "high demand") | Patient retries in the runner. Measure the error rate in the smoke test, and decide with the section 3 switch rule. |
| Low judge agreement | Database check and said-vs-did stay the gate; judge reported as secondary with its kappa. |
| Simulator drives failures (Gemini Flash-Lite may be weaker than tau2's default, gpt-4.1) | Simulator audit; pre-registered exclusion rule; reported separately. |
| Said-vs-did finds very few cases | Describe the failure type on all runs; report counts next to rates; the 2x2 still shows the result. |
| A tau2 label looks wrong | Check tau2's `task_issues/` first. Flag in `DEVIATIONS.md`; never silently change it. |
| Results files too large for GitHub | Gzip, one file per task, each under 50 MiB. |

---

## 15. How Claude Code should work on this

1. Start by reading tau2-bench's README, getting-started and CLI docs at the pinned commit. Summarize the exact commands before running anything.
2. Small commits with clear messages. Never rewrite history after the `prereg` tag.
3. Before any long run: show Aakash the config, the expected number of calls and tokens (cached and uncached), and how it fits the free limits. Run only after he says go.
4. Never invent numbers, task IDs or results. If something is unknown, write `[TODO]` and tell Aakash.
5. Any change from this spec or `PREREG.md` goes into `DEVIATIONS.md` with the date and reason, and Aakash approves it first.
6. Do not write the decision or the memo's conclusions. Draft tables, charts and evidence; Aakash writes the judgment.

---

## 16. Review notes (Nov 23, 2026)

Checked against tau2-bench commit `768f3d8` (Nov 20, 2026) and provider docs on Nov 23, 2026.

**Confirmed**
- Retail has 114 tasks, with a 74 train / 40 test split in `split_tasks.json`.
- The runner flags listed in section 8.1 exist.
- Groq free tier for `openai/gpt-oss-120b`: 30 requests/min, 1K requests/day, 8K tokens/min, 200K tokens/day. Cached tokens do not count toward Groq's limits (since Oct 2025), but Groq subtracts them after processing.

**Changed in this revision**
- $0 confirmed as a hard rule. Agent fallbacks now keep open models first; Gemini is the last resort.
- Task success is the database check only. tau2's retail reward also includes LLM-judged NL assertions, whose default judge is a paid model. These are now a secondary metric.
- Added a v1 baseline on the test split, so the held-out before/after claim in the resume bullet is real.
- Fix check reruns all 30 v1 tasks, not only failures.
- CIs account for repeated trials of the same task. Threshold math added to section 7.
- Personas added to the run plan. Labeling source and blinding made explicit.
- Said-vs-did is compared with tau2's built-in LLM reviewer. A 2x2 chart is the headline.
- Schedule dates removed. No deadline.

**Found during setup (Nov 23, 2026)**
- tau2 at `768f3d8` is τ-bench 2.0. English retail has 50 tasks rewritten in place since 1.x (same IDs). The 114 tasks and the 74 / 40 split are unchanged. We pin 2.0 because its reviewed task fixes help us, and we do not compare to the leaderboard.
- `tau2 run` scores with evaluation type `all`, which calls the paid NL-assertion judge (`gpt-5.4-mini`) on retail. There is no CLI flag to change that judge. The runner calls tau2's Python API with evaluation type `env` instead.
- tau2 checks communicated facts with a paid semantic judge (`gpt-5.5`) by default. The runner sets the substring scorer, which uses no LLM. Under `env` scoring it is not called anyway.
- tau2 saves only prompt and completion tokens per message. The runner patches this at run time (no edits to tau2) to also keep cached tokens, reasoning tokens and the provider's rate-limit headers.
- LiteLLM's own retries do not wait between attempts. The runner turns them off and does exponential backoff with jitter itself. A daily-cap or request-too-large error stops the run cleanly, and rerunning the same command resumes.
- tau2 leaves infrastructure errors out of the score, counts them separately, and retries them on resume. This matches the error rules in section 7.
- tau2's default concurrency is 3. The runner allows 1 or 2.

**Not verified yet (check during setup)**
- Whether Groq prompt caching applies on the free tier, and whether the 8K per-minute check counts the full prompt before caching. *Moot: Groq is no longer the agent (see below).*
- Real token use per conversation. The 100K uncached and 10K to 20K cached figures are estimates. *Measured with Gemma 4 (`smoke-gemma-2`): about 70K prompt tokens and 10 agent calls per conversation, 42% cached (section 9).*
- NVIDIA build.nvidia.com limits and terms for gpt-oss-120b (forum posts say about 40 requests/min). *Resolved: ruled out (see below).*
- Mistral free plan monthly cap, and which open-weight models it includes. *Resolved: ruled out (see below).*
- Gemini free-tier requests per day for Flash and Flash-Lite (public reports conflict). *Resolved Nov 26: Gemini Flash models allow 20 a day and Gemini 3.x Flash-Lite 500 a day (AI Studio dashboard).*
- Gemma 4 free-tier limits, and whether its tool calls work through LiteLLM and tau2. *Added Nov 26, 2026. Tested the same day: tool calls work over two turns, and the limits are in section 9. The free endpoint was very busy: 16 of 19 test calls got 503 "high demand".*

**Routing change (Nov 26, 2026, approved by Aakash)**

Details and sources are in `docs/limits.md`.
- Groq smoke test (Nov 23): one agent request was 8,064 tokens, and Groq rejected it against its 8,000 tokens-per-minute cap. A request above that cap can never pass. In tau2's published gpt-4.1 retail run, 23% of conversations have a request over 8,000 tokens (largest 10,575). Groq is ruled out for the agent. The Groq user simulator (gpt-oss-20b) also twice sent malformed replies that Groq rejected.
- NVIDIA build.nvidia.com: its trial terms (Sept 19, 2025) allow only "internal testing and evaluation", may use credits, and section 4.2 forbids distributing Generated Content. That conflicts with publishing transcripts. Ruled out.
- Mistral: its docs say Free mode gives the main chat models "a limit of 0", and API use needs prepaid pay-as-you-go credits. On Aakash's account every model refused. Ruled out by the $0 rule.
- Other hosts checked: Cerebras (expiring trial, card), Ollama Cloud (free plan ended), SambaNova and OpenRouter (too few requests a day), Vercel AI Gateway (needs a payment method), Cloudflare Workers AI (about 5 conversations a day; kept as a slow fallback).
- New routing: agent `gemini/gemma-4-31b-it` (Gemma 4 31B, Apache 2.0, open-weight, native function calling on the Gemini API free tier). User simulator: Gemini Flash-Lite on the same API (one provider per run). Judge: Groq gpt-oss-20b, because the judge must be a different family from the agent [Aakash to confirm].
- The self-hosting framing in section 11 still holds: Gemma 4 is open-weight and smaller to host than gpt-oss-120b.
- The runner now refuses a run whose agent and user simulator use different providers, and its dry run warns when the largest expected request is over a model's per-minute token cap.

**Smoke test (Nov 26, 2026)**

- `smoke-gemma`: 3 of 3 conversations finished and none were lost. Gemma's tool use was correct. Both 0 scores were caused by the user simulator, which confirmed the exchange and sent `###STOP###` in the same message, so the agent never got to act.
- In a replay of that moment, thinking (`reasoning_effort: medium`) removed the early stops: 0 of 4, against 2 of 4 without it. Aakash approved thinking on medium for the user simulator.
- `smoke-gemma-2` (same 3 tasks, thinking on, Nov 26): no early stops; every conversation ended after the agent made the expected change. 3 of 3 finished, none lost, 58 minutes. 84 of 130 API calls needed a retry. Details in `docs/limits.md`.
- **Routing decided (Nov 26, 2026, approved by Aakash):** keep `gemini/gemma-4-31b-it` as the agent and `gemini/gemini-3.5-flash-lite` with thinking on medium as the user simulator. The setup phase is closed.
- Still open, for Aakash: [N] in the section 3 switch rule; whether its 5% API error rate counts failed calls (65% in `smoke-gemma-2`, all retried) or lost conversations (0%); and the judge.
