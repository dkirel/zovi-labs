# 0007: Prospector search providers

## Context

Web search was part of the model provider ([0006](0006-prospector-model-providers.md)), and only the Anthropic client has it. The Gemini profile therefore ran without search, which leaves the investigator with little beyond a business's own site. We want a demo that costs nothing, and Tavily has a free monthly allowance.

## Decision

- `search_tool.provider` in a model profile names a separate search provider. Without it, the model provider searches with its own tool, as before.
- A search provider is a client behind the same `Provider` interface, so searches keep the budget, call log and reuse of every other call. It charges per search and uses no model.
- `search_tool.discovery` turns search off for `discover` alone. The Gemini profile does this: up to 60 searches would each lead to as many as four pages, and each page costs a request from the daily quota.
- The client calls Tavily's one endpoint with `httpx`, which is already a dependency, instead of adding its SDK.
- Used-up credits or a bad key pause the run, like the same problems with a model provider.

## Consequences

- Any model provider can now be combined with Tavily.
- Search results stay leads. Claims still need a page that Prospector fetched itself.
- Tavily receives the queries, which name the businesses being researched.
- Tavily takes country names and the campaign holds a country code, so searches are not limited to the campaign's country. Queries have to name the place.
