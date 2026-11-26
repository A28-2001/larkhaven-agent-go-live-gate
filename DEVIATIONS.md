# Deviations

Every change from `PREREG.md` or `SPEC.md`, dated, with the reason. Aakash approves each one before it takes effect. Published as is.

`PREREG.md` does not exist yet. Changes made to `SPEC.md` before the `prereg` tag are listed in `SPEC.md` section 16.

| Date | What changed | From | To | Reason | Approved by |
|---|---|---|---|---|---|
| 2026-11-26 | Models for the agent, user simulator and judge (before the `prereg` tag; details in SPEC.md section 16) | Agent `groq/openai/gpt-oss-120b`, user simulator `groq/openai/gpt-oss-20b`, judge Gemini Flash | Agent `gemini/gemma-4-31b-it`, user simulator Gemini Flash-Lite (exact ID to come), judge `groq/openai/gpt-oss-20b` [judge to confirm] | Groq's free tier rejects requests over 8,000 tokens a minute. The NVIDIA and Mistral fallbacks fail on terms and the $0 rule. | Aakash, 2026-11-26 |
