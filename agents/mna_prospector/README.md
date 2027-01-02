# M&A Prospector

An independent, evidence-driven acquisition research prototype. It finds overlooked businesses that fit a configurable investment focus and writes a brief on each for a person to review. It does not contact companies or people, and it is not affiliated with or endorsed by any investment firm.

[`SPEC.md`](SPEC.md) describes the full design.

## What you get

A list of qualified leads as a web page, a CSV and a JSON file. Each lead has:

- its website, listed locations and phone numbers
- a scorecard: fit, coverage, and a grade with a reason and sources for each dimension
- a pass, fail or unknown for each gate, with the evidence behind it
- a brief: why it fits, the case against, ownership, technology, why now, and first questions for the founder
- every checked claim with its exact quote, date and link
- a list of what is not known

Businesses that fall short are listed too, with the reason.

## Status

It runs end to end, but it has only been tested offline, with a scripted model and synthetic web pages, and on map data for Florida. **The quality of real briefs has not been reviewed yet.** That review is the M1 checkpoint in the spec.

| Milestone | State |
|---|---|
| M0 Foundation | Done |
| M1 Evidence, judge, challenge, brief | Built. A person still has to approve a real brief |
| M2 Discovery, matching, screening | Built. No live run yet |
| M3 Business registries and Form D | Not built. The report says these were not checked |
| M4 Investigator with budgets and resume | Built. No live run yet |
| M5 Review UI | Not built. The report file stands in for it |
| M6 Evals, Docker image, tracing | The Docker image, and tracing |

Pages that need JavaScript to show their text are not rendered, so some modern sites give little evidence.

## Setup

Run everything from inside the repository. `make` needs its root.

1. `make setup`
2. `cp .env.example .env`, then set `DATABASE_URL` and the key of your model provider: `GOOGLE_API_KEY` for Gemini, or see [Switch models](#switch-models). Web search needs `TAVILY_API_KEY`, or another choice under [Web search](#web-search). For the local database below, use `postgresql://user:password@localhost:5432/zovi`.
3. `docker compose -f deploy/docker-compose.yml up -d postgres`
4. `make migrate`
5. `uv run prospector sync` fetches the reference data described below. It is free and takes a few minutes the first time.
6. `uv run prospector check` confirms the config, prices, database, key and [tracing](#tracing) without spending anything.

### With Docker only

On a machine without `uv` and `make`, run everything in a container. Do step 2 above, then:

```bash
docker compose -f deploy/docker-compose.yml run --rm --build prospector-migrate
docker compose -f deploy/docker-compose.yml run --rm prospector sync
docker compose -f deploy/docker-compose.yml run --rm prospector check
```

The first command builds the image, starts Postgres and creates the tables. Repeat it after pulling new code. For every other command in this file, replace `uv run prospector` with `docker compose -f deploy/docker-compose.yml run --rm prospector`. `.env`, `agents/conf/` and the data folder are shared with the container, so changes to config need no build and reports appear in the usual folder. Checkpoints are kept in Postgres instead of SQLite.

### Config

Config is in [`agents/conf/base/mna_prospector/`](../conf/base/mna_prospector/): `settings.yaml` says how to run, and the other files what to look for and how to judge it. Put your own values in the git-ignored `agents/conf/local/mna_prospector/`, as described in [Configuration](../README.md#configuration). Paths below that start with `conf/` are in `agents/`.

`prospector.identity.operator_contact` is optional, and belongs in `local/`. If you set it, every website that is visited sees it.

## Run

Start with one business you know, to judge the quality of a brief:

```bash
uv run prospector run-one --url https://example.com --max-cost 3 --force-brief
```

Then run the whole campaign:

```bash
uv run prospector prospect --limit 5 --max-cost 15
```

This discovers, screens and investigates, then writes the report to `agents/mna_prospector/data/reports/`.

| Command | What it does | Paid |
|---|---|---|
| `check` | Checks the setup | no |
| `sync` | Fetches reference data that is missing. `--refresh` fetches all of it again | no |
| `discover` | Finds businesses in Overture Maps and web search. `--free` uses map data only | yes |
| `screen` | Reads home pages and drops clear mismatches | yes |
| `run` | Investigates queued businesses. `--dry-run` shows the plan and the most it can cost | yes |
| `run-one` | Researches one business from its website | yes |
| `prospect` | Runs all the steps, `sync` included | yes |
| `report` | Writes the report again | no |
| `calls` | Lists model calls that were cut off, and allows a retry | no |

### Cost and interruptions

- `--max-cost` is a hard limit for the command. A business also has its own limit, $2.50 by default (`conf/base/mna_prospector/policy.yaml`).
- When the limit is reached, run the same command again to continue. Finished model calls are stored and not paid for twice.
- A call that was cut off may have been billed, so it is not repeated by itself. `prospector calls` lists it, and `prospector calls --retry <id>` followed by `prospector run --retry-failed` sends it again.
- `screen`, `run` and `run-one` can overlap on one database. Each skips the businesses that another command has or has dealt with. Do not run two of `sync`, `discover` or `prospect` at once.
- A call that was cut off counts as the most it may have cost, so reported costs can be higher than the bill.
- Paid commands stop if the prices in the model profile are older than `prospector.models.pricing_review_days`, 90 days by default.

## Tracing

Paid commands record every model call and search in [Langfuse](https://langfuse.com), with the prompt, answer, tokens and cost. To set it up:

1. Sign up in the US region, at [us.cloud.langfuse.com](https://us.cloud.langfuse.com). The free plan is enough. Create a project, and an API key in its settings.
2. Set `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` in `.env`.
3. Only for a project in another region or on your own server (Langfuse 4.59 or later, which our SDK needs), set its address in `agents/conf/local/settings.yaml`, for example:

   ```yaml
   observability:
     langfuse_base_url: https://cloud.langfuse.com
   ```

4. `uv run prospector check` signs in and shows the state of tracing. It records nothing.

Traces are in the `prospector` environment. Each command is one session and prints its name. Each investigated business is one trace with all its calls, its status and why it stopped. A failed one has the level `ERROR`. A call from discovery or screening is a trace of its own.

- **Data:** traces hold whole prompts, including the text of fetched pages ([0013](../../docs/decisions/0013-prospector-traces-real-runs.md)). API keys, and passwords in `DATABASE_URL` and `PROSPECTOR_FETCH_PROXY`, are replaced by `[secret]`.
- **Turn it off:** set `prospector.tracing.enabled: false` in `agents/conf/local/mna_prospector/settings.yaml`. Then nothing connects to Langfuse.
- **Keys:** without any, commands work and say that they are not traced. With only one, or keys that do not work, paid commands stop before the first paid call.
- **Not traced:** commands that make no model calls, `run --dry-run` and `discover --free` included.

## Switch models

`prospector.models.profile` in `conf/base/mna_prospector/settings.yaml` is the only place that picks the model. It names a file in `conf/base/mna_prospector/models/`. That file sets the provider, the model for each role, prices and limits.

| Profile | Provider | Use it for |
|---|---|---|
| `gemini` (default) | Gemini, through LangChain | Real research and tests, also on the free tier |
| `anthropic` | Anthropic SDK | Real research with stronger models, at a higher price |

For Gemini, create a key in [Google AI Studio](https://aistudio.google.com/apikey) and set `GOOGLE_API_KEY` in `.env`. For web search, see [below](#web-search). To check that a model works, run `make test-live`: it sends real requests, including one web search unless search is off, but reads only made-up web pages.

- **Data:** Google may use free-tier content to improve its products, and people may read it. [Its terms](https://ai.google.dev/gemini-api/terms) also say not to send personal information there, such as the names of owners on a business's website. We accept this risk, because the research uses public information only ([0012](../../docs/decisions/0012-prospector-gemini-for-research.md)). To avoid it, turn on billing for the key's Google Cloud project. Do not research confidential targets on either tier.
- **Quota:** the free tier limits requests per minute and per day. The profile paces requests, and a run that uses up the day's quota pauses. Run the same command again the next day.
- **Cost:** reported costs use the paid rates, although the free tier charges nothing. `--max-cost` therefore still protects you if billing is on.
- **Discovery:** `discover` uses map data only, because every page that a search finds costs a Gemini request. Set `search_in_discovery: true` in the profile to search there too.
- **Mixed results:** one database holds the results of every model. Screening verdicts belong to a campaign. Claims belong to a business, and later runs on it use them in every campaign. To compare models, give one of them a separate `DATABASE_URL` and `prospector.checkpoints.sqlite_path`; a new campaign is not enough.

To add another provider, follow the steps in `agents/common/src/agents_common/llm/providers/__init__.py`.

## Web search

The investigator has a `web_search` tool, and `discover` searches for businesses that people write about. `prospector.web_search.provider` in `settings.yaml` picks who runs the searches. It does not depend on the model.

| Value | Searches with | Needs |
|---|---|---|
| `tavily` (default) | [Tavily](https://tavily.com), with any model | `TAVILY_API_KEY`, from [app.tavily.com](https://app.tavily.com) |
| `native` | The model provider's own search tool | The `anthropic` profile |
| `off` | Nothing. The investigator does not get the tool, and works from the business's own site and links | |

- **Cost:** a Tavily search uses one credit. The free plan has 1,000 a month. Reported costs use the pay-as-you-go rate in `conf/base/mna_prospector/search/tavily.yaml`.
- **Data:** Tavily receives the search queries, which name the business.
- **Interruptions:** a command that would search does not start without a key. When the credits run out, the run pauses. To go on without search, set `off` and run the command again.

## Change the target

A campaign in `conf/base/mna_prospector/campaigns/` joins a focus (sector, gates and rubric) with a geography. Add YAML files for a new sector or place and pass `--campaign <name>`. No code change is needed, and a test runs a second sector and state to prove it. `conf/base/mna_prospector/sources.yaml` holds the blocked sites, the data sources and their thresholds. Run `prospector sync` after changing a region or a source.

## Reference data

Config holds choices. Facts about the world are not kept in this repository: `prospector sync` derives them from public sources and stores them in the database (`prospector.reference_sets`).

| Data | Derived from | Used to |
|---|---|---|
| Outline of the region | Overture Maps divisions | Keep only places inside the region |
| Chains | Websites that at least 25 listings share under one name, in the region and 8° around it | Drop chain locations before any paid step |
| Shared hosts | Websites that listings with unrelated names share, such as booking tools | Avoid merging unrelated businesses |
| Website tools | The open [webappanalyzer](https://github.com/enthec/webappanalyzer) catalogue | Name the tools a website uses |

Smaller chains are left to the home-page check. The thresholds are in `conf/base/mna_prospector/sources.yaml`.

## Code map

| Path in `src/prospector/` | What it holds |
|---|---|
| `cli.py`, `runner.py` | Commands, and running a campaign |
| `reference.py`, `sources/` | Reference data, and everything read from outside |
| `discovery/`, `resolve/` | Finding businesses, and the rules that group them into brands |
| `graph.py`, `nodes.py`, `tools.py` | The investigation of one business |
| `steps/` | Screening, research, checking, grading, scoring, challenge and brief. Each holds the task text, answer format and checks of its model call |
| `evidence/` | Quotes, origins, freshness, conflicts and ownership rules |
| `llm.py` | Opens the shared model gateway with Prospector's prompts and call log |
| `report/` | The lead report |
| `db/` | Tables, shared queries and stored results |

Model calls, tracing, sessions, checkpoints, page fetching and small helpers are not specific to Prospector. They are in [`agents/common/`](../common/README.md).

## Test and lint

```bash
uv run pytest agents/mna_prospector
```

```bash
make lint
```

Tests use synthetic pages and a scripted model. They never use the network or a paid API, apart from the [live tests](#live-tests). The Postgres tests need `TEST_DATABASE_URL`, and **they drop the `prospector` schema's tables in that database**, so never point it at your working one. They are skipped locally when it is unset, and CI treats a skip as a failure.

### Live tests

```bash
make test-live
```

This sends real, paid requests to the model profile you chose. They are traced whenever `.env` has Langfuse keys (see [Tracing](#tracing)), whatever `prospector.tracing.enabled` says. Each test prints a link to its trace. Traces are in the `live-tests` environment, and one `make test-live` is one session. Without keys the tests run untraced and say so. With keys that do not work they fail before any paid call.
