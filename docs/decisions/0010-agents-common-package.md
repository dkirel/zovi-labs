# 0010: What agents share is in agents/common

## Context

Prospector was the first agent, so model calls, Langfuse tracing, checkpoints, database sessions and page fetching were all built inside it. Little of that is about prospecting, but it was tied to Prospector's tables, settings, prompts and schema name. A second agent would have had to copy it.

## Decision

- `agents/common/` is a package, `agents_common`, that every agent may import. It never imports an agent, and agents never import each other. A test checks both.
- What differs per agent is passed in: the call log's table, the prompt folder, the schema name, the name shown to websites and the settings.
- It is not in `shared/`, because pipelines depend on that and would get the model libraries too.
- Code that any agent would need goes there without waiting for a second agent. `shared/` keeps its rule of two projects.
- Each agent has its own `model_calls` table, in its own schema, so that agents can be deployed and migrated apart.
- Prospector keeps what depends on its subject, such as evidence rules, the store of fetched pages, and the way it runs campaigns.

## Consequences

- Earlier records name paths such as `prospector/llm/tracing.py`. They are now in `agents_common`, under the same names.
- Prospector's tables, config and request keys did not change, so there is no migration and stored calls are still reused.
- A change to `agents/common/` runs the tests of every agent.
- Model profiles, with their prices, are still separate for each agent. If two agents use the same models, their prices have to be updated twice.
