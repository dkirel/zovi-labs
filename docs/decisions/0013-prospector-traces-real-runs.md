# 0013: Prospector traces real runs by default

## Context

[0012](0012-prospector-gemini-for-research.md) allowed tracing real research in Langfuse, page text included, but only the live tests did it. The first real briefs have to be judged, and for that the prompts and answers behind them are needed. [0009](0009-prospector-live-test-tracing.md) expected a setting that is off by default.

## Decision

- `prospector.tracing.enabled` in `agents/conf/base/mna_prospector/settings.yaml` turns tracing of paid commands on or off. It is committed as on, so that the normal command traces by itself, in Docker too. The code's own default is off.
- It belongs to Prospector and not to all agents, because each agent has to decide whether its prompts may leave the machine.
- One command is one session, and one investigated business is one trace, in the `prospector` environment. Calls from discovery and screening are traces of their own in that session.
- Without keys, a command runs untraced and says so. With one key or keys that do not work, it stops before the first paid call. Commands without model calls do not connect, apart from `check`, which signs in to report the state.
- Traces never hold secrets. The keys in `.env`, and the passwords in its URLs, are removed from each whole span before it is sent. The SDK's own masking does not reach a span's status and events, where errors are.
- Live tests keep their own tracing and ignore the setting.

## Consequences

- A password that is an ordinary word, as in `.env.example`, is also replaced where a page uses that word.
- Whoever has Langfuse keys in `.env` sends whole prompts and the text of fetched pages to Langfuse, unless they turn the setting off.
- If Langfuse cannot be reached when a paid command starts, the command stops. Turn the setting off to work without it. If it fails later, the command goes on and those traces are lost.
- A business that is continued by a later command has one trace for each command.
- A stored answer that is reused is not a model call, so it is not in the trace. `model_calls` stays the cost record.
