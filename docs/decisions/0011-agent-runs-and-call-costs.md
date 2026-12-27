# 0011: One command per run, and costs counted before they are known

## Context

Two commands on one database could work on the same business, and one took a call that the other was still waiting for as cut off. A call that was cut off was missing from the cost of its run, so a resumed run could pass its limit. Retries went around the pacing for low quotas. Settings depended on the folder that a command was started from.

## Decision

- `agents_common.locks` uses Postgres advisory locks. A run is locked while a command works on it, and a model call while it is being sent. Another command skips the run, or waits for the call and reuses its answer.
- We chose these over a "claimed until" column. A lock ends with its connection, so a run that crashed can be resumed at once, and no migration is needed.
- A run checks after every step that it still has its lock, and stops if the connection was lost. The connection has short keepalives, so that an idle one is not dropped.
- Screening skips a business that another command has moved on. `sync`, `discover` and `prospect` are not made to overlap.
- `model_calls.cost_usd` starts as the most that a call can cost, and is corrected when the answer arrives. A call that was cut off keeps the high value.
- Provider clients send a request once. `RetryingClient` repeats it, around the pacing.
- Settings, `.env` and relative paths in settings start at the closest folder upwards that has `agents/conf/base`. An agent stops without one.

## Consequences

- Each lock uses a database connection of its own: up to two for each business that is worked on at the same time.
- A connection pooler has to work per session. In transaction mode, the locks would not hold.
- Reported costs can be higher than the bill, and never lower because of a lost call.
- Calls that were cut off before this change keep a cost of zero.
