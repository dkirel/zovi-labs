# 0007: Prospector search providers

## Context

Web search was part of the model provider ([0006](0006-prospector-model-providers.md)), and only the Anthropic client has it. With Gemini, the investigator had little to work with beyond a business's own site. We want the same search tool whichever model we use, and to be able to turn it off.

## Decision

- `PROSPECTOR_WEB_SEARCH` picks who searches, separately from the model profile: `tavily` (the default), `native` for the model provider's own tool, or `off`.
- Tavily's search depth and price are in `config/search/tavily.yaml`. A profile's `search_tool` describes only the provider's own search. `load_config` puts the chosen one in its place, so the rest of the code sees one search tool or none.
- A search provider is a client behind the same `Provider` interface, so searches keep the budget, call log and reuse of every other call. It charges per search and uses no model.
- The investigator is the only step with tools. When search is off, it is not offered `web_search`.
- `search_in_discovery` in a model profile turns search off for `discover` alone. The Gemini profile does this: up to 60 searches would each lead to as many as four pages, and each page costs a request from the daily quota.
- The client calls Tavily's one endpoint with `httpx`, which is already a dependency, instead of adding its SDK.
- A missing key stops a command before it starts. Used-up credits or a refused key pause the run, like the same problems with a model provider.

## Consequences

- Every model provider, including ones added later, can search the web without extra work.
- Runs with the `anthropic` profile now need a Tavily key as well, unless `native` or `off` is set.
- Search results stay leads. Claims still need a page that Prospector fetched itself.
- Tavily receives the queries, which name the businesses being researched.
- Tavily favours results from the campaign's country but does not limit a search to it, so the tool asks the investigator to name the place. Tavily takes country names and the campaign holds a code. `config/search/tavily.yaml` maps the ones in use, and other countries are not favoured.
- Sites that may not be fetched are excluded in the search itself, so they do not take up results.
