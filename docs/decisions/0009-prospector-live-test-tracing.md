# 0009: Langfuse traces the Prospector live tests only

Partly replaced by [0012](0012-prospector-gemini-for-research.md): real research may be traced too. [0013](0013-prospector-traces-real-runs.md) adds the setting, which is on.

## Context

`make test-live` sends real requests, but their prompts and answers were gone once the temporary test database was. The spec names Langfuse for tracing, off by default because traces include fetched page text.

## Decision

- `TracedProvider` in `prospector/llm/tracing.py` wraps any `Provider` and records each request as a Langfuse generation, with its tokens and the cost from our own price list. The gateway does not know about it.
- Only the live tests use it. The pages they read are made up, so no page text about a real business leaves the machine. The one exception to made-up content is `test_a_web_search`: it sends a fixed query about the Overture Maps Foundation to the real web, and its results are traced. Commands such as `prospector run` are not traced.
- Tracing is on when `.env` has Langfuse keys, and off without them. Keys that do not work fail the live tests before anything is paid for, because the SDK would only log the problem.
- We do not use Langfuse's LangChain callback. It would miss calls through the Anthropic SDK and Tavily.

## Consequences

- Each test is one trace, in the `live-tests` environment. One `make test-live` is one session.
- A repeat that a provider client does itself, for example after a rate limit, is part of the same generation.
- `model_calls` stays the cost record.
- Tracing real research needs a setting that is off by default, and a decision about page text.
