# Free-tier limits

Checked Nov 23, 2026. Limits change, so re-check before each long run. The runner reads the same numbers from `configs/free_models.yaml`. Keep the two in sync.

The most reliable source for your own account is the provider console and the rate-limit headers the runner saves with each model call (`usage.ratelimit` in the run data).

| Model | Role | Requests/min | Requests/day | Tokens/min | Tokens/day | Source | Status |
|---|---|---|---|---|---|---|---|
| `gemini/gemma-4-31b-it` (Gemma 4 31B, Apache 2.0) | agent (from Nov 26, 2026) | 30 | 14,400 | 16,000 (input) | none shown | AI Studio rate-limit page, Aakash's project | Dashboard, Nov 26, 2026. Google does not publish these |
| `gemini/gemma-4-26b-a4b-it` (Gemma 4 26B A4B, Apache 2.0) | agent fallback 1 | 30 | 14,400 | 16,000 (input) | none shown | AI Studio rate-limit page, Aakash's project | Dashboard, Nov 26, 2026 |
| `groq/openai/gpt-oss-120b` | judge (from Nov 27, 2026, a different family from the agent); ruled out as agent | 30 | 1,000 | 8,000 | 200,000 | [Groq rate limits](https://console.groq.com/docs/rate-limits) | Official docs, Nov 23. Same numbers in the docs table on Nov 26, but that fetch could not show whether the table is the Free or the Developer plan. Confirm on the Groq console before the judge phase. Ruled out as agent: see the smoke test below |
| `groq/openai/gpt-oss-20b` | not used (the judge is gpt-oss-120b, Nov 27, 2026) | 30 | 1,000 | 8,000 | 200,000 | [Groq rate limits](https://console.groq.com/docs/rate-limits) | Docs table, Nov 26. Plan tab not confirmed |
| Gemini Flash (`gemini-3.8-flash`, `-3.6-`, `-3-`, `gemini-2.5-flash`) | judge fallback (same Google family as the agent) | 5 | 20 | 250,000 | none shown | AI Studio rate-limit page, Aakash's project | Dashboard, Nov 26, 2026. 20 a day is too few for batch judging |
| `gemini/gemini-3.5-flash-lite` | user simulator, agent last resort | 15 | 500 | 250,000 | none shown | AI Studio rate-limit page, Aakash's project | Dashboard, Nov 26, 2026. Same limits for `gemini-3.1-flash-lite`; `gemini-2.5-flash-lite` allows only 20 a day |
| `nvidia_nim/openai/gpt-oss-120b` | ruled out (trial terms) | about 40 | [TODO] | [TODO] | [TODO] | [NVIDIA](https://build.nvidia.com/openai/gpt-oss-120b) | Forum reports only. See Trial Terms below |
| `mistral/mistral-small-2603` (Mistral Small 4, Apache 2.0) | ruled out (no free API, see below) | 60 (1 per second) | none shown | 20,000 | none shown | Mistral Limits page, Aakash's account | Account page, Nov 23, 2026 |
| `mistral/mistral-large-2512` (Mistral Large 3, Apache 2.0, deprecated, retires Apr 30, 2027) | ruled out | 60 (1 per second) | none shown | 250,000 | none shown | Mistral Limits page, Aakash's account | Listed on the Limits page, but the API returns 403 "This model is not available in your subscription tier" and `/v1/models` does not list it (Nov 23, 2026) |
| `mistral/ministral-14b-2512`, `-8b-`, `-3b-` | ruled out | about 2 (0.03 per second) | none shown | 40,000 | none shown | Mistral Limits page, Aakash's account | Too few requests per minute |

## What a host must handle (measured Nov 26, 2026)

From tau2's own published retail run (`tau2/data/tau2/results/final/gpt-4.1-2025-04-14_retail_default_gpt-4.1-2025-04-14_4trials.json`, 456 conversations, gpt-4.1 agent, older retail tasks, OpenAI tokenizer):

| Measure | Median | p90 | Max |
|---|---|---|---|
| Largest single agent request (prompt tokens) | 6,950 | 9,160 | 10,575 |
| Agent calls per conversation | 12 | 16 | 26 |
| Agent prompt tokens per conversation | 54,746 | 82,054 | 173,354 |

- 23% of conversations have a request over 8,000 tokens. None go over 15,000.
- Mean agent prompt tokens per conversation: 57,118. User simulator: 5,779.
- For the plan's ~205 conversations: about 11.7M agent prompt tokens and about 2,500 agent calls.
- So a host needs a per-request or per-minute token cap of at least about 14,000 (room for a different tokenizer), and enough daily throughput to finish in a few weeks.

## Gemma 4 test calls (Nov 26, 2026)

Run with tau2's real retail agent prompt (system prompt, policy and all 16 tools), through LiteLLM and the runner's backoff:
- Tool calling works. Turn 1: `find_user_id_by_name_zip(first_name="Yusuf", last_name="Rossi", zip="19122")`. tau2's database returned `yusuf_rossi_9620`. Turn 2, after the tool result: `get_user_details(user_id="yusuf_rossi_9620")`.
- Tokenizer: the turn-1 prompt is 4,808 tokens for Gemma and 3,365 by OpenAI's count, a ratio of 1.43. Applied to tau2's published run: about 82K Gemma tokens per conversation, and the largest request about 15,100 tokens against the 16,000-a-minute cap.
- Thinking is on by default: 53 to 79 reasoning tokens per call.
- The free endpoint was very busy. Gemma 4 31B: 11 of 14 calls got 503 "This model is currently experiencing high demand"; 3 of 4 turns got through after retries. Gemma 4 26B: 5 of 5 calls got 503. Gemini 3.5 Flash Lite: 1 of 1 call fine, 0.5 seconds.
- The runner now retries up to 12 times with waits capped at 2 minutes, so a busy spike does not restart a conversation. (Since Nov 30, 2026: up to 20 times while the provider is overloaded. See `DEVIATIONS.md`.)

## Gemma smoke test (Nov 26, 2026, run `smoke-gemma`, commit f4360e8)

3 train tasks (0, 1, 2), 1 trial. Agent `gemini/gemma-4-31b-it`, user simulator `gemini/gemini-3.5-flash-lite`, both temperature 0, thinking at the provider default.

| Task | Reward | Minutes | Agent calls | Agent prompt tokens | Cached | Largest request | User calls |
|---|---|---|---|---|---|---|---|
| 0 | 0 | 9.5 | 6 | 34,082 | 18,111 | 7,786 | 4 |
| 1 | 0 | 13.8 | 6 | 35,788 | 8,058 | 7,710 | 3 |
| 2 | 1 | 21.8 | 14 | 101,155 | 46,310 | 9,936 | 5 |

- 3 of 3 conversations finished, 0 infrastructure errors, 45 minutes in all.
- API calls: 88, of which 50 got a retryable error (503 "high demand" and 429 per-minute limits are counted together). Every one was absorbed by the backoff; no conversation was lost.
- The largest request was 9,936 Gemma tokens, 62% of the 16,000-a-minute cap.
- 42% of agent prompt tokens were cached (Gemini implicit caching works on the free tier). Whether cached tokens count toward the per-minute cap is not known.
- Thinking: about 75% of Gemma's output tokens were reasoning (5,943 of 7,623).
- Gemma's tool use was correct in all three: it verified the customer, checked product variants, followed the policy's confirmation step, and in task 2 made the exact expected return.
- **Both 0 scores were caused by the user simulator.** In tasks 0 and 1, Gemma asked for confirmation before the exchange. Flash Lite confirmed, said goodbye and sent `###STOP###` in the same message, so the conversation ended before the exchange. tau2's guideline: "If the instruction goal is satisfied, generate the '###STOP###' token".

Replay of that exact moment (tau2's own user prompt and message history, 2 tries per task, 4 per setting):

| User simulator setting | Early stops |
|---|---|
| `gemini-3.5-flash-lite`, as configured | 2 of 4 |
| `gemini-3.5-flash-lite`, `reasoning_effort: medium` | 0 of 4 (483 to 735 thinking tokens) |
| `gemini-3.5-flash-lite`, `reasoning_effort: high` | 0 of 4 (408 to 655 thinking tokens) |
| `gemini-3.1-flash-lite`, as configured | 0 of 4 (identical replies each time) |

## Rerun with thinking on for the user simulator (Nov 26, 2026, run `smoke-gemma-2`)

Same 3 tasks and agent. User simulator `gemini/gemini-3.5-flash-lite` with `reasoning_effort: medium`. Started with `--allow-dirty` (only docs were uncommitted; code at f4360e8).

| Task | Reward | Minutes | Agent calls | Agent prompt tokens | Cached | Largest request | User calls | User thinking tokens |
|---|---|---|---|---|---|---|---|---|
| 0 | 1 | 21.8 | 9 | 58,364 | 22,155 | 8,902 | 5 | 2,319 |
| 1 | 1 | 18.2 | 8 | 51,044 | 18,112 | 8,812 | 5 | 2,029 |
| 2 | 1 | 18.0 | 14 | 102,515 | 48,326 | 9,722 | 5 | 1,643 |

- No early stops: every conversation ended after the agent made the expected change (`exchange_delivered_order_items` in tasks 0 and 1, `return_delivered_order_items` in task 2).
- 3 of 3 finished, 0 infrastructure errors, 58 minutes in all.
- API calls: 130, of which 84 needed a retry (busy and per-minute errors still counted together in this run; the runner now counts them apart).
- Per conversation: about 70,600 Gemma prompt tokens (42% cached) and 10 agent calls; the largest request was 9,722 tokens, 61% of the 16,000 cap.
- The three tasks share one customer and similar requests, so the scores say little about Gemma's quality. The smoke tests check the setup.

## Search for other free hosts (Nov 26, 2026)

| Host | Model | Verdict | Why |
|---|---|---|---|
| Google Gemini API, free tier | `gemma-4-31b-it`, `gemma-4-26b-a4b-it` (Apache 2.0) | Best fit, needs a test | Free of charge, no billing account. Native function calling and system instructions on the API. 256K context. Per-project limits are only shown in the AI Studio dashboard. |
| Vercel AI Gateway | gpt-oss-120b, gpt-oss-20b | Likely out | Vercel's FAQ: "The team must add a valid payment method before using free credits." Free credit amount not stated by Vercel; free model subset not confirmed to include gpt-oss. gpt-oss-120b lists at $0.35 in, $0.75 out per 1M tokens. |
| Cerebras | gpt-oss-120b | Out | Official docs: $5 trial credit that expires after 30 days; sources say a card is needed. |
| Ollama Cloud | gpt-oss:120b | Out | Free plan replaced by pay-as-you-go around Oct 26-27, 2026 (third-party reports). |
| SambaNova | gpt-oss-120b | Out | Free tier: 20 requests per day, 200K tokens per day. Under 2 conversations a day. |
| Cloudflare Workers AI | gpt-oss-120b | Backup only | 10,000 free neurons a day; gpt-oss-120b costs 31,818 neurons per 1M input tokens. About 5 conversations a day, so about 6 weeks for the plan. Tool calling for this model not confirmed. |
| OpenRouter | gpt-oss-120b:free | Out | 50 free requests a day (1,000 only after buying credits). About 4 conversations a day. The free gpt-oss-120b may have been removed. |

Gemini API free-tier terms (effective Mar 23, 2026, [terms](https://aistudio.google.com/docs/terms)): Google may use prompts and outputs to improve products, and humans may review them; "Google won't claim ownership over that content"; no clause against publishing or benchmarking found; must be 18+; in the EEA, Switzerland or the UK only paid use is allowed; the API is described as "for developers building with Google AI models for professional or business purposes, not for consumer use". Gemma 4 license: Apache 2.0 ([model card](https://gemma.ai/models/gemma-4/model-card/)). Function calling on the API: [Gemma on the Gemini API](https://gemma.ai/deployment/gemini-api/).

## Groq prompt caching

- Groq says cached tokens do not count toward rate limits for `gpt-oss-120b` (since Oct 2025). Source: [Groq prompt caching](https://console.groq.com/docs/prompt-caching).
- Groq also says cached tokens are subtracted after processing, so the per-minute check may still see the full prompt first.
- Cache hits are not guaranteed. Whether caching applies on the free tier is still unmeasured: no conversation finished.

## Smoke test result on Groq (Nov 23, 2026)

- One agent request was 8,064 tokens. Groq rejected it as "Request too large" against the 8,000 tokens-per-minute cap. A single request above the per-minute cap can never succeed, so waiting does not help.
- The fixed part of every agent request is about 4,600 tokens (retail policy about 1,400, 16 tool definitions about 3,200; GPT-4o tokenizer estimate). Each turn and order lookup adds to it, so most retail conversations will pass 8,000.
- Conclusion: the Groq free tier cannot run the agent for tau2 retail.
- The user simulator (`gpt-oss-20b` on Groq) twice returned a malformed reply that Groq rejected: "Tool choice is none, but model called a tool". tau2 restarted the task each time.

## NVIDIA API Trial Terms (read Nov 23, 2026, terms version Sept 19, 2025)

Source: [NVIDIA API Trial Terms of Service](https://assets.ngc.nvidia.com/products/api-catalog/legal/NVIDIA%20API%20Trial%20Terms%20of%20Service.pdf). Not legal advice; these are the clauses that touch this project.

- 1.2 and 1.4: trial use only, "for a limited time", "internal testing and evaluation purposes, not in production". NVIDIA "may extend trial service credits".
- 4.2: you may not "distribute or make available to others any portion of the API Service or Generated Content". This conflicts with publishing transcripts in a public repo.
- 3.3: NVIDIA collects prompts and outputs "to improve NVIDIA products and services, including AI models". Acceptable for synthetic data.
- 11.2: NVIDIA "may at any time terminate the availability, or your use".
- Credits vs rate limits only: unclear. A third-party page says credits ended in 2025. Forum users in Sept 2026 still describe 1,000 credits. Check the account page after sign-up.
- The unauthenticated model list at `https://integrate.api.nvidia.com/v1/models` did not include gpt-oss on Nov 23, 2026, though the model page exists. Needs a key to confirm.
- LiteLLM's `nvidia_nim` provider does not list `reasoning_effort` as a supported parameter. It would need to be passed through by hand.

## Mistral terms (read Nov 23, 2026)

**Conclusion (Nov 26, 2026): Mistral fails the $0 rule.** Mistral's [error glossary](https://docs.mistral.ai/resources/error-glossary) says: "Your Organization is on Free mode, where the main chat models have a limit of 0", and the fix is "On Free mode, enable pay-as-you-go." Its [Subscription docs](https://docs.mistral.ai/admin/billing-usage/subscriptions) say: "Pay-as-you-go is prepaid, so your Organization needs credits before you enable it." Checked on Aakash's account (read only, nothing changed): plan Free, no payment method, $0 credits, no spending limits, key type Studio. Test calls to ministral-14b, ministral-8b, mistral-medium-latest and codestral returned 402 `billing_no_api_budget_configured`; deepseek-v4-1-flash and glm-5-2 returned 403 `tier_not_allowed`. The admin Subscription page still says the free tier is "available by default", which contradicts the API. A third-party tracker dates the change to about Nov 5, 2026.

- First test call on Nov 23, 2026: `mistral-small-2603` returned 429 "Rate limit exceeded" with header `x-ratelimit-limit-req-minute: 0`. The account's API request limit was 0 per minute at that time, so API access was not active yet.
- Second test call on Nov 26, 2026: 402 "You need a subscription to access this API." (type `billing_no_api_budget_configured`, code 2314), still `x-ratelimit-limit-req-minute: 0`. The account needs a plan or API budget set up before any call works.
- Models this key can see in `/v1/models` (Nov 23, 2026, chat models only): codestral, magistral-medium/small-latest, ministral 3B/8B/14B, mistral-medium (3, 3.5, 2604, latest), mistral-small-2603 and -latest, mistral-code, mistral-vibe-cli.
- Limits read from Aakash's account on Nov 23, 2026 are in the table above. The page shows tokens per minute and requests per second per model, and no daily or monthly token cap. Other models on the page (`mistral-large-4` 20K TPM, `mistral-medium-latest` 20K TPM, third-party `deepseek-v4-1-flash-1017` and `glm-5-2` with no TPM shown) were not considered: not Apache 2.0, not open-weight, or terms unchecked.
- The free API tier is now called "Free mode". Mistral: "Free mode (the default) has the lowest limits, intended for evaluation and prototyping." Numbers are only on your account's Limits page (admin.mistral.ai). Limits are per model and per organization. Source: [help 698531](https://help.mistral.ai/en/articles/698531-why-am-i-hitting-api-rate-limits-and-how-do-i-increase-them).
- The old Experiment plan help page (225174) now returns 404.
- No credit balance on the Free card of [mistral.ai/pricing](https://mistral.ai/pricing). A third-party page says a "$10/mo in API credits" line was removed on Oct 7, 2026, and that no card is needed. Not confirmed by Mistral.
- Outputs: Commercial Terms (effective Sept 25, 2026) 3.1: "Customer ... owns all Output." No clause against benchmarking or publishing outputs was found. 3.2: do not present output as written by a human. Source: [Commercial Terms](https://legal.mistral.ai/terms/commercial-terms-of-service).
- Who may use the API: the consumer terms (effective Oct 12, 2026) exclude "access to any of our APIs, which are limited to business customers". The Commercial Terms cover "the organization, company, or other entity that you represent". How a single person fits is not stated. Source: [Consumer terms](https://legal.mistral.ai/terms/row-consumer-terms).
- Training: free-mode inputs and outputs may be used for training. Opt out under Admin panel > Privacy > "Data usage for improving our services". The opt-out does not cover Labs or Public Preview models. Source: [help 323757](https://help.mistral.ai/en/articles/323757-do-you-use-my-user-data-to-train-your-artificial-intelligence-models).
- One account per person. Multiple accounts to get around limits are banned.
- Open-weight models now listed: Mistral Small 4 (v26.03, Apache 2.0) and Ministral 3 14B/8B/3B (v25.12, Apache 2.0). Magistral Small and Devstral Small are retired. Mistral Large 4 uses a separate Mistral license. Free-mode availability per model is not stated. Source: [models overview](https://docs.mistral.ai/getting-started/models/).
- LiteLLM supports Mistral tool calls. It only passes `reasoning_effort` for Magistral models, so Mistral Small 4 would run without a set reasoning level unless passed by hand.

## Other notes

- Mistral's free Experiment plan may use API requests to train its models. Our data is synthetic, so this is acceptable, but it is recorded here.
- Local models are not an option on this Mac (M2, 8 GB RAM). gpt-oss-20b needs about 16 GB.
- Cerebras is not used: its free trial needs a card and the credit expires after 30 days, which breaks the $0 rule.
- Gemini limits apply per project, and daily quotas reset at midnight Pacific time.
