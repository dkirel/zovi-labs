# 0012: Prospector uses Gemini for real research

## Context

The Gemini profile was meant for cheap tests, with Anthropic as the default for real briefs. Prospector is a pet project for now, so low cost matters more than the best model or strict privacy. The chosen model was also set in several places that could disagree.

## Decision

- Gemini is the default profile, for real research as well as tests.
- We accept that Google may use free-tier content to improve its products.
- Real research may be traced in Langfuse, with whole prompts and the text of fetched pages. This replaces that part of [0009](0009-prospector-live-test-tracing.md).
- All models share one database.
- `prospector.models.profile` in `agents/conf/base/mna_prospector/settings.yaml` is the only place that picks the model. The code has no default for it. `prospector.models.pricing_review_days` is the only limit on the age of prices, and profiles no longer have their own.

## Consequences

- The evidence, scoring and budget rules are the same for every model. A person still has to review the first real briefs, and nothing is known yet about how good Gemini's are.
- Confidential targets must not be researched on this setup. Review this decision if the project stops being a pet project.
- The commands do not trace by themselves yet. That needs a setting.
- Results are stored per campaign, not per model. Comparing models takes a new campaign.
