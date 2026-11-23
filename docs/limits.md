# Free-tier limits

Checked Nov 23, 2026. Limits change, so re-check before each long run. The runner reads the same numbers from `configs/free_models.yaml`. Keep the two in sync.

The most reliable source for your own account is the provider console and the rate-limit headers the runner saves with each model call (`usage.ratelimit` in the run data).

| Model | Role | Requests/min | Requests/day | Tokens/min | Tokens/day | Source | Status |
|---|---|---|---|---|---|---|---|
| `groq/openai/gpt-oss-120b` | agent | 30 | 1,000 | 8,000 | 200,000 | [Groq rate limits](https://console.groq.com/docs/rate-limits) | Official docs |
| `groq/openai/gpt-oss-20b` | user simulator, judge fallback | [TODO] | [TODO] | [TODO] | [TODO] | Groq console | Not checked |
| Gemini Flash `[exact ID TODO]` | judge | [TODO] | [TODO] | [TODO] | [TODO] | Google AI Studio | Public reports conflict |
| Gemini Flash-Lite `[exact ID TODO]` | judge fallback, agent last resort | [TODO] | [TODO] | [TODO] | [TODO] | Google AI Studio | Public reports conflict |
| `nvidia_nim/openai/gpt-oss-120b` | agent fallback 1 | about 40 | [TODO] | [TODO] | [TODO] | [NVIDIA](https://build.nvidia.com/openai/gpt-oss-120b) | Forum reports only |
| Mistral open-weight `[model TODO]` | agent fallback 2 | 60 (1 per second) | [TODO] | 500,000 | [TODO monthly cap] | [Mistral help](https://help.mistral.ai/en/articles/225174-what-are-the-limits-of-the-free-tier) | Per-minute official, monthly not |

## Groq prompt caching

- Groq says cached tokens do not count toward rate limits for `gpt-oss-120b` (since Oct 2025). Source: [Groq prompt caching](https://console.groq.com/docs/prompt-caching).
- Groq also says cached tokens are subtracted after processing, so the per-minute check may still see the full prompt first. [TODO: smoke test]
- Cache hits are not guaranteed. Whether caching applies on the free tier: [TODO: smoke test].

## Other notes

- Mistral's free Experiment plan may use API requests to train its models. Our data is synthetic, so this is acceptable, but it is recorded here.
- Cerebras is not used: its free trial needs a card and the credit expires after 30 days, which breaks the $0 rule.
- Gemini limits apply per project, and daily quotas reset at midnight Pacific time.
