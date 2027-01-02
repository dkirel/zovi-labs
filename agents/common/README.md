# agents/common: `agents_common`

What every agent needs, whatever it does. Agents import from here and from `shared/`, never from each other. This package never imports an agent: anything specific to one, such as its tables, prompts, schema name or settings, is passed in.

It is apart from `shared/` because it brings in the model libraries, which pipelines do not need.

## Modules

| Module | What it holds |
|---|---|
| `llm/gateway.py` | `ModelGateway`: model calls with validation, spending limits, a log, and reuse of stored answers |
| `llm/tracing.py` | Langfuse: `open_langfuse` connects, `TracedProvider` records every request of the provider it wraps, `open_trace_session` traces one command, and `TraceSummary` shows the first request and last reply or error on the trace itself |
| `llm/redaction.py` | Removes the secrets in the settings from every trace before it is sent |
| `llm/providers/` | One client per model or search API, and the registry that lists them. Its docstring says how to add one |
| `llm/config.py` | Model profiles, and `load_models` to read one with the chosen web search |
| `llm/costs.py`, `llm/call_log.py`, `llm/errors.py` | Prices and limits, the stored calls, and what can go wrong |
| `llm/provider.py` | The format of requests and replies that all providers share |
| `prompting.py` | `PromptLibrary` for an agent's versioned `prompts/`, and `untrusted` to fence off text from outside |
| `settings.py` | `AgentSettings`, the base of every agent's settings, with the provider keys |
| `config.py` | `ConfigFolder`: typed YAML files from `agents/conf/base/<name>/`, with `local/` on top |
| `db.py` | Sessions, the base for tables in an agent's own schema, and the columns of its call log |
| `locks.py` | `hold_lock`: locks between the threads and processes that share a database |
| `migrations.py` | The Alembic environment, called from an agent's `migrations/env.py` |
| `checkpoints.py` | LangGraph checkpointer: SQLite locally, Postgres when deployed |
| `web/` | `Fetcher`, which reads pages safely and follows robots.txt, and `parse_page` |
| `testing.py` | Pytest helpers: tracing of live tests, offline checks of what is traced, and Postgres tests that CI may not skip |
| `utils/` | Small helpers for text, URLs and time |

## Model calls in a new agent

1. Add the call log to the agent's tables:

   ```python
   SCHEMA = "my_agent"


   class Base(Record, DeclarativeBase):
       metadata = schema_metadata(SCHEMA)
       type_annotation_map = COLUMN_TYPES


   class ModelCall(ModelCallRecord, Base):
       __tablename__ = "model_calls"
   ```

2. Put a prompt for each role in `prompts/<role>.md`, starting with `version: 1`. The search tool of a model provider also needs `search.md`.
3. Add a model profile to `agents/conf/base/my_agent/models/`, with a model for each role and their prices.
4. Open the gateway:

   ```python
   settings = MyAgentSettings()
   folder = ConfigFolder(CONF_DIR / "base/my_agent", CONF_DIR / "local/my_agent")
   models = load_models(folder, ModelConfig, settings.model_profile, settings.web_search)
   check_pricing(models, settings.pricing_review_days, utc_now().date())

   gateway = ModelGateway(
       make_provider(models, settings),
       CallLog(open_sessions(settings.database_url, SCHEMA), ModelCall, "my-agent calls"),
       PromptLibrary(Path(__file__).parent / "prompts"),
       models,
       CostMeter("command", max_cost),
       make_search_provider(models, settings),
   )
   ```

`agents/mna_prospector/src/prospector/` does this in `db/models.py`, `llm.py` and `services.py`.

## Tracing

Nothing is traced unless an agent asks for it, because traces hold whole prompts. To trace a command, give the agent a setting for it and wrap its providers before giving them to the gateway:

```python
with open_trace_session(settings, "my-agent", enabled=settings.tracing, tell=print) as tracing:
    provider = tracing.wrap(make_provider(models, settings), models)
    ...
    with tracing.trace("One piece of work") as store_result:
        store_result(work(provider))
```

The command is one Langfuse session, also for calls from worker threads, and each `trace` groups the calls inside it. An error raised inside a `trace` marks it as failed. Work that returns its failures instead passes the reason as `store_result(result, error=reason)`. Traces are sent when the command ends, also after an error. Without keys, or when not enabled, the same code runs untraced.

`open_langfuse` removes secrets from everything that is sent, errors included: each `SecretStr` setting, and the password in any setting that is a URL. So give a new secret the type `SecretStr`, and pass the settings class that has all of the agent's secrets.

For live tests, import the fixtures from `agents_common.testing`, as Prospector's `tests/test_live.py` does.

## What belongs here

Code that would be the same in an agent with a different job. Code that knows about an agent's subject stays with that agent.

## Test

```bash
uv run pytest agents/common
```

Tests need no network and no keys.
