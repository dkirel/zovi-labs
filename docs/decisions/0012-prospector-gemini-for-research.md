# 0012: Prospector uses Gemini for real research

Partly replaced by [0013](0013-prospector-traces-real-runs.md): the commands now trace by themselves.

## Context

The Gemini profile was meant for cheap tests, with Anthropic as the default for real briefs. Prospector is a pet project for now, so low cost matters more than the best model or strict privacy. The chosen model was also set in several places that could disagree.

## Decision

- Gemini is the default profile, for real research as well as tests.
- Real research may run on the free tier, because it uses public information only.
- We accept the risk that comes with it. Google may use free-tier content to improve its products, and people may read it. [Google's terms](https://ai.google.dev/gemini-api/terms) (effective 2026-03-23) also say not to send personal information there, and public pages about a business often name its owners and staff. Turning on billing for the key's Google Cloud project avoids this: Google then does not use the content to improve its products. The code cannot see which tier a key is on, so the choice is up to whoever runs it.
- Real research may be traced in Langfuse, with whole prompts and the text of fetched pages. This replaces that part of [0009](0009-prospector-live-test-tracing.md).
- All models share one database, except when comparing them.
- `prospector.models.profile` in `agents/conf/base/mna_prospector/settings.yaml` is the only place that picks the model. The code has no default for it. `prospector.models.pricing_review_days` is the only limit on the age of prices, and profiles no longer have their own.

## Consequences

- The evidence, scoring and budget rules are the same for every model. A person still has to review the first real briefs, and nothing is known yet about how good Gemini's are.
- Confidential targets must not be researched on this setup. Review this decision if the project stops being a pet project.
- The commands do not trace by themselves yet. That needs a setting.
- Real research costs nothing in Gemini calls on the free tier, within its request limits. With billing on, it costs about the rates in the profile, and `--max-cost` limits it.
- If Prospector is offered to users in the EEA, Switzerland or the UK, the terms require billing.
- Claims belong to a business, and every later run on it uses them, whichever model or campaign they came from. A new campaign therefore does not separate models. Comparing them takes a separate `DATABASE_URL` and `prospector.checkpoints.sqlite_path`.
