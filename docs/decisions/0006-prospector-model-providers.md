# 0006: Prospector model providers

## Context

Prospector called the Anthropic SDK directly. We want to switch between model APIs with a setting, first to run live tests on Gemini's free tier, and to add others, such as OpenAI, without touching the workflow.

## Decision

- `PROSPECTOR_MODEL_PROFILE` names a file in `config/models/`: a provider, a model per role, prices and limits.
- The rest of the code sees one format for requests and replies (`llm/provider.py`). It is the block format of Anthropic's Messages API, which the checkpoints, call log and tests already used.
- `llm/providers/` holds the clients. Its registry is the only list of providers.
- Claude stays on the Anthropic SDK, which exposes prompt caching, strict tools and web search as we use them. Every other provider goes through one LangChain client. What an API does differently is declared in an `Integration`, such as `GEMINI`.
- A provider's own message is stored next to the converted reply and sent back unchanged. Gemini needs this for its thought signatures.
- Retries stay in our code, not in LangChain, because a request that timed out may have been billed.
- A used-up daily quota pauses a run like a bad key does, instead of failing the business.

## Consequences

- Adding a provider takes a package, a key, a registry entry and a profile. The gateway and the workflow do not change.
- (Web search has since become independent of the model, see [0007](0007-prospector-search-providers.md).) The Gemini profile has no web search, because Google Search grounding is not part of the free tier. LangChain providers can gain search later by filling in `ProviderRequest.search`.
- Prompts are tuned for none of the other models. A profile that passes `make test-live` works, but says nothing about the quality of its briefs.
- Results are not separated by model in the database. (All models now share one, see [0012](0012-prospector-gemini-for-research.md).)
- Calls stored before this change get new keys, also with the `anthropic` profile. Finished calls would be paid for again, and calls waiting for an operator would be sent again without approval. No live run had been recorded by then, so there is no migration. A database that does hold calls needs its open runs finished before upgrading. From now on, unused request fields are left out of the key, so a new optional field does not change it.
