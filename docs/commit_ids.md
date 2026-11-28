# Commit IDs before and after the email change

Before the first push (Nov 27, 2026), every commit's author and committer email changed to GitHub's private no-reply address. That changed every commit ID, because an ID is computed from the commit's contents, including the email. Nothing else changed: the files, messages, names and dates at each pair are identical.

Run records made before the change name the old IDs: `data/ledger.csv`, `configs/smoke*.resolved.yaml`, `data/runs/smoke*/run_info.json.gz` and `docs/limits.md`. They were kept as recorded, because they were true when each run happened. Use this table to find the new ID.

The tree ID is the fingerprint of a commit's files. Both commits of a pair have the same tree ID, checked when this table was written. Check a new commit with `git rev-parse <new ID>^{tree}`.

| Old ID | New ID | Tree ID | Date | Commit |
|---|---|---|---|---|
| `a30d5f3` | `9359848` | `cd1bfa639a4e` | 2026-11-23 | Add tau2-bench submodule pinned at 768f3d8 |
| `5f58055` | `2176871` | `a9a0a9b9bd02` | 2026-11-23 | Add uv project scaffold, MIT license, README and env example |
| `b30a912` | `b69de5a` | `2b97661658f1` | 2026-11-23 | Add spec, deviations log and free-tier limits |
| `ca9e3c7` | `97a0ce5` | `4c8dd452d32b` | 2026-11-23 | Add resumable runner with free-model check, backoff, quota stop and ledger |
| `791317a` | `c5082ce` | `c8fe1b278403` | 2026-11-23 | Add runner safety tests and CI workflow |
| `d76743b` | `580c340` | `dd8fb86046e2` | 2026-11-23 | Stop the run on a bad API key and let .env override shell keys |
| `3b23b86` | `9589888` | `cdd84bdff9f7` | 2026-11-26 | Switch the agent to Gemma 4 31B on the Gemini API free tier |
| `677f4e9` | `d0c3fd8` | `501c0ef4a214` | 2026-11-26 | Keep local paths and account IDs out of run outputs; add Groq smoke records |
| `f4360e8` | `2d96aea` | `da939824e13c` | 2026-11-26 | Record Gemma 4 limits and test results; add the Gemma smoke config |
| `c8876ee` | `ce18ef3` | `89bc72d23892` | 2026-11-26 | Keep Gemma 4 31B; turn on thinking for the user simulator |
| `028a85e` | `2d3707c` | `afe549e7dcb9` | 2026-11-26 | Add the Gemma smoke records |
| `3ab8529` | `65509d9` | `2cd9fd9f4896` | 2026-11-27 | Add the Larkhaven client, the sealed-run configs and the run safeguards |
| `cef3334` | `70c87e2` | `d8b6338a16a4` | 2026-11-27 | Pre-register the go-live gate |
