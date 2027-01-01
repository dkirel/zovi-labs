# Prospector: build spec (v3, zovi-labs)

A configurable, evidence-driven acquisition research system. It finds exceptional, overlooked businesses that fit an investment focus and gives a human reviewer short, trustworthy, decision-ready briefs.

**v1 scope:** boutique wellness brands across Florida, ending in up to 10 reviewed briefs. Discovery and investigation remain bounded by the campaign limits and budget; a Florida-wide run does not imply exhaustive statewide recall.
**Home:** `agents/mna_prospector/` in the zovi-labs monorepo, with its review UI in `apps/prospector-review/`. The Python import package and CLI command are named `prospector`.
**Status:** independent prototype. It is not affiliated with or endorsed by any investment firm. Do not use any firm's logo or branding.

The root `CLAUDE.md` governs repo-wide conventions. If this spec conflicts with it, follow the root file and say so.

Paths in this spec are relative to `agents/mna_prospector/` unless they start with a top-level folder such as `apps/` or `deploy/`.

Build this one milestone at a time (section 14). Stop at the end of each milestone and report against its acceptance criteria.

---

## 1. Problem and success criteria

Small, founder-owned brands are poorly covered by deal databases. Producing names is easy. The hard parts are (a) finding exceptional brands others have missed, (b) judging whether they really are exceptional, and (c) being honest about ownership when private companies disclose little.

The user is one investment partner with about 30 minutes a week to review. Optimize for that person's meetings, not for brands processed.

**Headline measure: new meetings.** Count the recommended brands the reviewer would meet *and* did not already know.

| Measure | v1 target |
|---|---|
| New meetings | at least 3 |
| Recommended brands marked "would take a meeting" | at least half |
| Discovery recall on an independent reference list (section 13) | at least 80% |
| Qualifying brands wrongly screened out, in a 20-brand audit | at most 1 |
| Audited claims that the cited source actually supports | at least 95% |
| Ownership or control stated without explicit evidence | 0 |
| Brands wrongly merged or split, on the labelled set | at most 5% |
| Average model and search cost per investigated brand | under $2 |

Targets are starting assumptions. Report actual counts, not only percentages, because the samples are small. Report misses plainly.

**Never pad the list.** If only four brands clear the bar, recommend four.

### Not in v1

- Outreach, or drafting messages to founders
- Valuation, financial modelling or revenue estimates
- CRM sync, multi-user accounts, scheduled runs, cloud deployment
- Scraping Instagram, LinkedIn, Yelp or Google Maps
- Learned ranking weights
- Live runs outside the v1 focus and geography. The system must *support* others through config (section 6), and a test proves it.

---

## 2. Design principles

1. **Deterministic by default.** Discovery, matching, gating rules, scoring and research priority are ordinary code.
2. **One agent, separate evaluator calls.** Only the investigator chooses its own next step. After retrieval, a separate `grade` LLM-as-judge call evaluates the verified evidence against the configured gates and rubric; it does not share the investigator's conversation history or private reasoning. Claim verification, grading, challenging and brief writing are bounded structured model calls, not additional agents. Do not add agents.
3. **Evidence must support the claim, not merely exist.** Code checks that the quote is real. A separate model call checks that it supports the statement.
4. **"Unknown" is a valid answer.** Missing evidence is never a pass, a fail or a zero grade.
5. **The model grades, code scores.** Python computes totals, coverage, ranks and eligibility.
6. **Less information never helps a brand.** No change that removes evidence of quality may improve a rank.
7. **Spend research where it can change the decision.** Check disqualifiers first and stop early.
8. **Focus and geography are data.** No sector, city or dimension name appears in `src/`, apart from registry adapters.
9. **Web content is untrusted data.** It can inform claims. It can never change instructions, tools or budgets.
10. **Everything is resumable.** Killing the process must not lose work or repeat completed paid calls.

---

## 3. Stack

| Concern | Choice |
|---|---|
| Language and packaging | Python 3.11+, a member of the root uv workspace, sharing the root `uv.lock` |
| Quality checks | The root `ruff`, `pyright` and `pytest` config. No separate linter, type checker or lockfile |
| Orchestration | LangGraph. SQLite checkpointer locally, Postgres when deployed, chosen by a setting |
| Settings and logging | `workflows_shared` (`Settings`, `get_logger`). Subclass `Settings` for Prospector-only values |
| Models | Gemini by default. Claude goes through the Anthropic Python SDK, and other providers through LangChain chat models. Chosen by a setting, and called only through `agents_common.llm` |
| Database | Postgres 16 in its own `prospector` schema, SQLAlchemy 2 with `psycopg` 3, Alembic |
| Geodata | DuckDB reading Overture Maps Places GeoParquet, pinned to a recorded release and queried with the current `taxonomy` fields |
| Fetching | `httpx` and `trafilatura`, with Playwright as fallback |
| Matching and near-duplicates | `rapidfuzz` plus rules; model only for ambiguous pairs |
| Review UI | A separate app, `apps/prospector-review/`: FastAPI, Jinja2, HTMX (no JavaScript build step) |
| CLI | Typer, command name `prospector` |
| Local environment | The Postgres service in `deploy/docker-compose.yml` |
| Tracing | Langfuse, for the live tests. The pages they read are made up, and the one real web search has a fixed, harmless query. Real research may be traced too, page text included (decision 0012), but the commands do not do it by themselves. The `model_calls` table is the cost record |

Application data uses Postgres even locally. Only the LangGraph checkpointer switches between SQLite and Postgres. Accept the plain `postgresql://` form of `DATABASE_URL` and select the `psycopg` 3 driver in code.

Discovery, resolution and screening are application steps, not ML pipelines, so they live here as plain Python and not in Kedro. If a trained model is added later, its training belongs in `pipelines/`.

No vector database, message queue, cache server or second agent framework in v1.

The default profile, `gemini`, uses one model for every role (`conf/base/mna_prospector/models/gemini.yaml`). Model roles of the `anthropic` profile, set in `conf/base/mna_prospector/models/anthropic.yaml` (proposed values, not availability guarantees; validate them at implementation time):

| Role | Model |
|---|---|
| `screen`, `match` | `claude-haiku-5-5` |
| `investigate`, `verify`, `grade` | `claude-sonnet-5-6` |
| `challenge`, `brief` | `claude-opus-5-6` |

Before writing integration code, read the current docs for LangGraph persistence, Anthropic structured outputs and the Anthropic web search tool. Tool version strings and APIs change, so do not rely on memory. Pin package versions in the project dependency constraints and record the selected API tool version/model IDs in config. At implementation time, verify model availability with Anthropic's Models API or current model docs; treat price entries as a dated snapshot and retain the official pricing URL. Relevant references: [LangGraph checkpointers](https://docs.langchain.com/oss/python/langgraph/checkpointers), [Anthropic structured outputs](https://platform.claude.com/docs/en/build-with-claude/structured-outputs), [Anthropic web search](https://platform.claude.com/docs/en/agents-and-tools/tool-use/web-search-tool), [models](https://platform.claude.com/docs/en/models/overview), [pricing](https://platform.claude.com/docs/en/about-claude/pricing), and [Overture Places](https://docs.overturemaps.org/guides/places/).

Anthropic structured JSON output and server-search citations are not a single reliable boundary: JSON output is incompatible with citation blocks, and newer-model output may stop with `schema_enforcement_failed` or omit useful array entries. Use Anthropic web search only to produce discovery leads. Fetch candidate source pages through Prospector's own guarded fetcher, then make separate structured model calls for verification, grading and other typed decisions. Validate `stop_reason`, required fields, nullable unknowns and array cardinality before using any response; malformed or incomplete responses fail closed and are recorded as failed calls, not silently coerced.

Cost accounting must include both token charges and Anthropic server-tool charges. The web-search tool is billed per search request in addition to tokens, so record `server_tool_use.web_search_requests` from usage and multiply by the configured, dated search price. A model turn is not equivalent to one search. Each price record includes `as_of`, `source_url`, token-rate fields and applicable tool-rate fields; validate prices as fresh for 90 days by default, configurable through `pricing_review_days`. Refuse paid runs when a required price is unset or stale; do not make manual price editing the normal prerequisite for M1.

---

## 4. Architecture

```
 campaign = focus + geography + policy
          |
   [1 discover]  ->  places and leads
          |
   [2 resolve]   ->  brands, legal entities
          |
   [3 screen]    ->  screened_out, or queued
          |
 +--------+------------- LangGraph, one thread per candidate -------------+
 |                                                                        |
 |  [4a check disqualifiers] -> [5 verify] -> gate failed? -> rejected    |
 |                                  | no                                  |
 |  [4b investigate] -> [5 verify] -> [6 grade] -> [7 score: pure code]   |
 |        ^                                             |                 |
 |        |                             cannot reach bar? -> below_bar    |
 |        |                                             | no              |
 |        +---- one follow-up at most ---- [8 challenge]                  |
 |                                             |                          |
 |                                          [9 brief]                     |
 +--------+---------------------------------------------------------------+
          |
   [10 review UI]  ->  pursue / watch / pass / needs research
```

Steps 1 to 3 are batch jobs over Postgres. Steps 4 to 9 are one graph run per candidate, with bounded concurrency (default 4). Steps 4a, 4b and the follow-up are the same agent with different questions and budgets.

**LLM-as-judge boundary:** once the candidate's research batch is complete (or a research stage stops), the `verify` step first screens and labels the evidence; then `grade` is invoked as a fresh model request using only the verified, current evidence pack, unresolved conflicts, campaign rubric and gate definitions. It does not receive the investigator's transcript, hidden reasoning, proposed grades or unsupported claims. This is a new model-call context, not a second LangGraph agent or a new candidate thread: the investigation and evaluator steps remain in the same resumable per-candidate graph run, while `agents_common.llm` sends the judge request without prior conversation messages. The judge cites stored claim IDs; deterministic code checks every cited claim and applies all scoring, ownership, freshness, strength, coverage and recommendation rules. A separate `challenge` call later reviews the evidence and provisional scorecard for counterarguments; it does not replace the judge or directly set the final score.

**Human review is a database queue, not a LangGraph `interrupt`.** A review may take weeks and nothing waits on it. Choosing "needs research" starts a new run seeded with the reviewer's question.

### Candidate status

A **candidate** is one brand evaluated in one campaign. The same brand can be a candidate in several campaigns, reusing its documents and claims but never its grades.

Main path: `discovered -> resolved -> queued -> investigating -> recommended -> decided`

| Other status | Meaning |
|---|---|
| `screened_out` | Clear sector or location mismatch before research |
| `rejected` | A gate failed on supported evidence |
| `below_bar` | Even the best case for the unknowns would not reach the recommendation bar |
| `needs_evidence` | Could reach the bar, but evidence is too thin to recommend |
| `not_recommended` | Well evidenced, but short of the bar |
| `failed` | Technical failure, with the error stored |

Enforce transitions in one function and test them. A decision of "needs research" returns a candidate to `queued`.

---

## 5. Repository layout

```
agents/conf/base/mna_prospector/   # agents/conf/local/mna_prospector/ overrides it, git-ignored
  settings.yaml              # runtime settings: model profile, search, paths
  policy.yaml                # evidence and recommendation floors for every campaign
  models/                    # one profile per provider: model per role, prices, limits
  sources.yaml               # blocked domains, rate limits, data sources and thresholds
  focuses/boutique_wellness.yaml
  geographies/florida.yaml
  campaigns/v1.yaml

agents/common/               # agents_common: model calls, tracing, sessions, checkpoints, page
                             # fetching and small helpers, for every agent

agents/mna_prospector/
  CLAUDE.md                  # Prospector-only rules; the root file still applies
  SPEC.md
  README.md
  Dockerfile                 # built from the repo root
  pyproject.toml
  alembic.ini
  migrations/
  src/prospector/
    graph.py                 # builds and compiles the graph
    state.py                 # graph state
    nodes.py                 # node functions, thin wrappers over the modules below
    tools.py                 # investigator tools
    prompts/                 # one versioned .md file per prompt; focus text is injected
    cli.py
    config.py                # pydantic models, validated at startup
    settings.py              # subclass of agents_common AgentSettings
    services.py              # what a run needs: config, database, model gateway, fetcher; opens them
    runner.py                # runs candidates and campaigns
    reference.py             # reference data, derived from public sources (6.6)
    llm.py                   # opens the shared model gateway with this agent's prompts and call log
    db/                      # models.py, queries.py, results.py
    discovery/               # places.py, search.py, linking.py, brands.py, run.py
    sources/                 # overture.py, technologies.py, form_d.py, documents.py
      registries/            # base.py (protocol), fl_sunbiz.py
    resolve/                 # normalize.py, match.py
    evidence/                # quotes.py, dedupe.py, freshness.py, conflicts.py, ownership.py,
                             #   pack.py, render.py
    steps/                   # screen.py, priority.py, research.py, verify.py, grade.py, score.py,
                             #   challenge.py, brief.py; each owns its task text, answer format and checks
    techstack.py             # names the tools a website uses
    report/                  # build.py, models.py, write.py, templates/
  evals/
    run.py
    templates/               # blank labelling files with instructions
  tests/
    fixtures/                # synthetic pages, and a second focus and geography
  data/                      # git-ignored: downloads, labels, checkpoints, briefs, eval results

apps/prospector-review/      # added in M5
  pyproject.toml  Dockerfile  README.md  src/prospector_review/  tests/
```

`graph.py`, `state.py`, `nodes.py`, `tools.py` and `prompts/` follow the repo's agent convention. If `nodes.py` grows past about 400 lines, propose splitting it instead of doing so silently.

### Changes outside this folder

Keep these minimal and call them out in the pull request:

| File | Change | When |
|---|---|---|
| Root `pyproject.toml`, `uv.lock` | Nothing by hand: `agents/*` covers this folder, and `uv lock` updates the lockfile | M0 |
| `.github/workflows/ci.yml` | A path filter for the `test-agent` job, which `ci-ok` needs. The review app needs a job of its own, **added to `ci-ok.needs`** | M0, M5 |
| `deploy/docker-compose.yml` | Enable the commented-out Postgres service and volume; bind it to localhost. Services that run the CLI and its migrations in a container | M0, M6 |
| `.env.example` | Prospector secrets, with placeholders only | M0 |
| `agents/conf/` | All Prospector config, in `base/mna_prospector/` | M0 |
| `agents/common/` | Whatever is not specific to Prospector | Any |
| `.dockerignore` | `agents/mna_prospector/data` | M0 |
| Root `Makefile` | `migrate` in M0; `test-live`; `prospector-review` in M5 | M0, M5 |
| `agents/README.md`, `docs/decisions/` | List the agent; one decision record per major choice, using the next free number | M0, M5 |

Do not change `pipelines/`. Do not move code into `shared/` until a second project needs it. Code that any agent would need goes in `agents/common/` (decision 0010).

**What stays out of git:** fetched pages, downloaded datasets, briefs, labels, reviewer notes and eval results about real companies. They go in `data/`, which the root `.gitignore` already covers. Test fixtures are synthetic, not copies of real websites.

---

## 6. Configuration

A **campaign** combines one focus with one geography. Changing sector or location means adding YAML, not editing code.

- **Focus:** what to look for and how to judge it.
- **Geography:** where to look and which public registries exist there.
- **Policy:** minimum evidence standards for every campaign. A focus may be stricter than policy but never looser. Startup fails if it tries.

Config is in `agents/conf/base/mna_prospector/`. Files at the same path in the git-ignored `agents/conf/local/mna_prospector/` add to it or change some of its values. `prospector.paths.config_dir` in `settings.yaml` points to another folder instead. Paths below start in `agents/`.

Validate all config at startup with readable errors. Store a hash of the resolved campaign config on every scorecard.

### 6.1 Campaign: `conf/base/mna_prospector/campaigns/v1.yaml`

```yaml
version: 1
name: v1
focus: boutique_wellness
geography: florida
max_recommendations: 10
max_investigations: 60
```

### 6.2 Policy: `conf/base/mna_prospector/policy.yaml`

```yaml
version: 1
recommendation:
  min_coverage: 0.75        # share of rubric weight backed by evidence
  min_fit_floor: 50         # score with every unknown counted as zero
evidence:
  independent_origins_for_strong: 2
  near_duplicate_similarity: 0.85
  max_age_days:             # applies to ongoing states, not dated events
    operating_status: 180
    pricing: 365
    leadership: 365
    ownership: 365
    demand: 730
    default: 730
budgets:                    # enforced in code
  disqualifiers: {tool_calls: 8, fetches: 4, usd: 0.30}
  investigate: {tool_calls: 18, fetches: 9, usd: 0.95}
  follow_up: {tool_calls: 6, fetches: 3, usd: 0.35}
  candidate_total_usd: 2.50 # includes every model call for the candidate
  max_calls_without_new_claim: 5
```

### 6.3 Focus: `conf/base/mna_prospector/focuses/boutique_wellness.yaml`

```yaml
version: 1
name: boutique_wellness
thesis: >
  Founder-owned wellness brands rooted in real-world connection and repeat
  community, with the potential to become enduring platforms, where technology
  strengthens the experience instead of replacing it.

include:
  - studio fitness (pilates, yoga, barre, strength, cycling, boxing)
  - bathhouse, sauna, cold plunge, contrast therapy
  - recovery and bodywork
  - day spa, social wellness club
exclude:
  - med spas and clinics delivering licensed medical care
  - franchise locations and corporate-owned chains
  - hotel or residential amenities not open to the public
  - online-only businesses

discovery:
  overture_taxonomy: []     # taxonomy.primary/hierarchy IDs, reviewed against the pinned release before M2
  search_templates:
    - "best new {term} {place}"
    - "{term} opening {place}"
    - "{term} waitlist OR membership {place}"
  search_terms: [pilates studio, yoga studio, bathhouse, sauna, recovery studio, wellness club]
  max_searches: 60

gates:
  sector_fit:
    kind: standard
    question: Is the core business in the included list and outside the excluded list?
    must_pass: true
  physical_presence:
    kind: standard
    question: Does it operate at least one location open to customers?
    must_pass: true
  no_institutional_capital:
    kind: ownership
    ownership_scope: capital
    question: Is there explicit evidence for or against institutional or strategic investors?
    must_pass: false
  control_feasible:
    kind: ownership
    ownership_scope: control
    question: Is there explicit evidence that it is, or is not, independently owned?
    must_pass: false

dimensions:
  brand_demand:
    weight: 30
    required: true
    independent_from_grade: 3
    min_strength: moderate
    question: Do customers want this more than comparable options?
    anchors:
      0: Evidence of weak demand, such as demand-driven closures or persistent deep discounting
      1: Evidence that the offer is interchangeable with nearby competitors
      2: Evidence of distinct positioning or favorable local coverage
      3: Clear excess demand, such as waitlists, sell-outs or premium pricing that holds
      4: Several independent sources show sustained excess demand or category leadership
  community:
    weight: 25
    independent_from_grade: 3
    question: Is the business rooted in repeated, real-world connection?
    anchors:
      0: Evidence that the model is purely transactional
      1: Community appears in marketing, and its described offer does not back it up
      2: Regular events or memberships
      3: Membership or ritual is central to the model, with outside corroboration
      4: Members visibly organize around the brand, confirmed by several independent sources
  platform_potential:
    weight: 25
    independent_from_grade: 4
    question: Could this become an enduring multi-location platform?
    anchors:
      0: Evidence that it depends on one person or one unrepeatable site
      1: Evidence of a failed or abandoned attempt to expand or standardize
      2: Repeatable format, or additional revenue lines
      3: Two or more sites operating, or a second announced with evidence
      4: Multiple sites with consistent quality and a team beyond the founder
  tech_leverage:
    weight: 20
    question: Would better technology strengthen the business without replacing the experience?
    anchors:
      0: Observed sophisticated, integrated stack
      1: Observed modern stack with minor gaps
      2: Observed standard tools, visibly disconnected
      3: Observed friction in booking, retention, membership or payments
      4: Several observed, costly gaps with an obvious path to fix them

questions:                  # what the investigator tries to answer
  - {id: ownership, serves: [no_institutional_capital, control_feasible], ask: "Which entity operates it, and is there explicit evidence of who owns or funded it?"}
  - {id: offer, serves: [sector_fit, physical_presence], ask: "What does it sell, where, and is it open now?"}
  - {id: demand, serves: [brand_demand], ask: "What independent evidence shows demand above comparable options?"}
  - {id: community, serves: [community], ask: "What shows repeated participation, not just marketing language?"}
  - {id: scale, serves: [platform_potential], ask: "How many sites are open, announced or closed, and who runs them?"}
  - {id: technology, serves: [tech_leverage], ask: "What tools are in use, and where is there visible friction?"}

triggers:                   # shown on the brief, never scored
  - new location or lease
  - senior operating hire
  - founder transition or succession signal
  - liquor, building or occupancy permit
```

**Config rules**

- Gate, dimension and question IDs are free text. Code loops over them and never names one.
- Every focus must define at least two gates with `kind: ownership`, with machine-readable `ownership_scope: capital` and `ownership_scope: control` respectively. Validate that both scopes exist exactly once (or document an explicit future multi-gate extension). Gate IDs remain free text; code applies ownership constraints by `kind` and `ownership_scope`, never by a hard-coded gate name.
- Weights must sum to 100. Every dimension must have five anchors. Every gate and dimension must be served by at least one question, and questions may only serve configured gates and dimensions.
- **Low anchors must describe evidence, not silence.** "No sign of demand" is not a valid anchor, because it turns missing information into a grade.
- Optional `policy_overrides` in a focus may only tighten policy.

### 6.4 Geography: `conf/base/mna_prospector/geographies/florida.yaml`

```yaml
version: 1
name: florida
country: US
region: FL
place_names: [Miami, Fort Lauderdale, West Palm Beach, Tampa, St. Petersburg, Orlando, Jacksonville, Gainesville, Tallahassee, Pensacola, Sarasota, Naples, Fort Myers, Key West]  # search anchors, not an exhaustive municipality list
registries: [fl_sunbiz]
```

### 6.5 The one limit on "configuration only"

Every state publishes business registry data differently. A campaign can change geography by config alone only when no new registry adapter is required. With `registries: []` there is no registry lookup, and briefs say so. Adding that state's registry later means one new adapter behind the `Registry` protocol, with no other code change. Overture, Form D, search and website research are intended to work across the US, subject to source coverage.

### 6.6 Reference data is derived, not configured

Config holds choices: thresholds, taxonomy values, search terms, budgets. Facts about the world never enter the repository. `prospector sync` derives them from public sources and stores them in `reference_sets`, keyed by the release and settings they came from:

- **Region outline:** the Overture `division_area` of the region, territorial waters included, so that islands and piers count.
- **Chains and shared hosts:** the domains that several Overture listings share, within the region and `chains.margin_degrees` around it. One name on most listings is a chain; many unrelated names are a shared host.
- **Website tools:** an open technology catalogue. A domain that several tools could claim names none.

Commands that need the data stop and ask for `prospector sync` when it is missing.

---

## 7. Data sources

| Source | Use | Notes |
|---|---|---|
| Overture Maps, places theme | Discovery | Places are published under CDLA Permissive 2.0 or Apache 2.0 depending on source; retain the per-record `sources` attribution/license. Pin the release and inspect its schema. Current releases use `taxonomy.primary`, `taxonomy.hierarchy` and `basic_category`; the legacy `categories` field was removed in the September 2026 release. |
| Web search | Discovery of new or missing brands; press, events, investors | Results are leads only. A claim must cite a page we fetched and stored. |
| Florida Sunbiz bulk files | Legal entity, status, filing date, officers | Quarterly and daily fixed-width files from the state's Data Access Portal. No official API. Stream the quarterly files and never load one whole. |
| SEC Form D data sets | Private capital raises | Quarterly ZIP files. For any request to sec.gov, use a truthful, configurable `User-Agent` containing an operator contact (email or URL) and stay under 10 requests per second. Do not invent a contact value; make the setting required before SEC requests are enabled. |
| Company websites | Offer, locations, pricing, team, technology | Main source for the investigator. |

Web search is part of the provider interface (`ProviderRequest.search`), with the Anthropic web search tool as the first implementation. `prospector.web_search.provider` picks who searches, whichever model is used: a search provider from `conf/base/mna_prospector/search/` (Tavily, the default), `native` for the model provider's own tool, or `off`. When it is off, the investigator is not given the `web_search` tool.

### Fetching rules

- Obey `robots.txt`. Identify the client honestly. At most 1 request per second per domain.
- Refuse domains in `sources.yaml`, including Instagram, LinkedIn, Facebook, TikTok, Yelp and Google Maps. A profile URL may be stored but never fetched.
- Never bypass a login, paywall, CAPTCHA or bot check. Record `blocked` and move on.
- Block private, loopback and link-local addresses, including after every redirect and DNS resolution; defend against DNS rebinding and validate every connection target. Apply the same restrictions to Playwright requests, subresources and downloads (prefer a network-restricted browser context). Redirects and retries remain subject to the per-domain rate limit and robots policy.
- Try static HTML first. Use Playwright only when extracted text is under 500 characters, and only in a constrained context that enforces the same blocked-domain, SSRF, robots, rate-limit and size rules; do not allow browser subrequests to bypass fetch policy.
- Cache by URL and content hash. Refetch after 14 days.

---

## 8. Data model

Everything lives in the `prospector` Postgres schema, including Alembic's version table, so other projects can share the database.

Use UUID keys and `created_at` everywhere.

| Table | Key fields |
|---|---|
| `campaigns` | name, focus, geography, config_hash, resolved_config |
| `places` | overture_id (GERS ID when present), release, name, address, lat, lon, taxonomy_primary, taxonomy_hierarchy, basic_category, operating_status, confidence, website, socials, source_attribution |
| `leads` | campaign_id, name, url, query, document_id |
| `brands` | name, primary_domain |
| `brand_places` | brand_id, place_id, match_method, confidence |
| `legal_entities` | registry, registry_id, name, status, filed_on, principal_address, officers (name and title only) |
| `brand_entities` | brand_id, entity_id, match_method, confidence, evidence_claim_id |
| `form_d_filings` | accession_no, issuer_name, address, filed_on, amount_sold, related_people |
| `candidates` | campaign_id, brand_id, status, status_reason, discovery_channels |
| `documents` | url, final_url, fetched_at, published_on, content_hash, text, source_type, origin_group_id |
| `claims` | brand_id, run_id, topic, claim_type, statement, value_json, quote, document_id, source_class, temporal_kind, as_of, support, support_note |
| `claim_conflicts` | claim_a_id, claim_b_id, resolution, winning_claim_id, reason |
| `gate_results` | run_id, gate, result (`pass`, `fail`, `unknown`), basis, claim_ids, rationale |
| `dimension_grades` | run_id, dimension, grade (0-4 or null), strength, claim_ids, adjustments, rationale |
| `scorecards` | run_id, fit, coverage, fit_floor, fit_ceiling, weak_share, recommended, blockers, config_hash |
| `briefs` | run_id, content_json |
| `reviews` | candidate_id, run_id, decision, would_meet, already_known, reason_code, note, reviewed_at |
| `comparisons` | campaign_id, brand_a_id, brand_b_id, choice, created_at |
| `runs` | candidate_id, status, prompt_versions, started_at, ended_at, stop_reason, cost_usd |
| `model_calls` | run_id, role, model, request_key (unique per exact logical request), status, response_json, tokens in and out, server-tool usage, cost_usd, latency_ms, cache_key |

**Enumerations**

- `source_class` describes who is *making the assertion*, not who published it: `self_reported`, `government`, `independent`, `direct_observation`. A news article quoting the founder is `self_reported`. Output from the tech stack detector is `direct_observation`.
- `support`: `unchecked`, `supported`, `partial`, `unsupported`, `contradicted`
- `claim_type`: `ownership_statement`, `investment_event`, `acquisition_event`, `franchise_statement`, `role_statement`, `officer_listing`, `operating_fact`, `demand_signal`, `community_signal`, `technology_observation`, `other`
- `temporal_kind`: `event` (happened on a date and does not expire) or `state` (true as of a date and can go stale)

**Privacy:** Sunbiz records contain addresses for individual officers, often home addresses. Drop them at parse time and never write them to the database or logs. Store only business-role information about people.

**Paid-call idempotency:** LangGraph checkpointing is not an exactly-once guarantee for external effects. Before issuing a paid model or search request, persist a `model_calls` row keyed by a deterministic hash of the role, model, prompt version, normalized input and tool configuration. Persist the response, usage and charge before the graph advances. On resume, reuse a completed result for the same key. If the process dies after the provider may have completed a request but before a response is committed, mark the call `indeterminate`; do not automatically issue a duplicate paid request. Surface it for explicit retry or operator resolution, and account for any charge that can be confirmed. This is required for the M4 crash-recovery acceptance test.

The LangGraph Postgres checkpointer is separate from application-domain tables, but both must be isolated under the `prospector` schema. Configure and test the checkpointer connection/search path and its setup routine so it does not create tables in `public`; retain separate migrations/ownership for application schema objects. Use `thread_id` values shorter than the backend's documented limit and stable per candidate/run.

---

## 9. Evidence rules

These apply to every campaign. Implement them in `evidence/` as pure functions where possible.

### 9.1 Two checks for every claim

1. **The quote exists (code).** `record_claim` rejects any quote not found verbatim in the stored document after whitespace and Unicode normalization, and returns the reason.
2. **The quote supports the claim (model, `verify` role).** A separate call sees only the statement, quote, surrounding paragraph, document title, URL, date and brand identity. It does not see the investigator's reasoning. It answers:
   - Is this about the same business, not one with a similar name?
   - Does the text support the *whole* statement, including numbers, dates and strength of wording?
   - Who is making the assertion, and what `claim_type` is it?

Results are `supported`, `partial`, `unsupported` or `contradicted`. For `partial`, the verifier may propose a narrower statement, which is stored as a new claim and checked once. Only `supported` claims reach grading. If the verifier and investigator disagree on `claim_type` or `source_class`, use the verifier's answer.

| Statement | Quote | Result |
|---|---|---|
| "Has a waitlist" | "Join our waitlist for our opening in March" | `unsupported`: a pre-launch list is not excess demand |
| "Sells out weekly" | "Our Saturday class sold out" | `partial`: supports one class only |
| "Founder-owned" | "Founded by Ana Ruiz in 2019" | `unsupported`: founding is not ownership |

### 9.2 Freshness

- Store `as_of` for each claim: the publication date, or the fetch date for a live company or registry page.
- A `state` claim older than its `max_age_days` is **stale**. It may appear as history but cannot support a gate result or grade.
- An undated third-party page cannot, by itself, support a gate result or a grade of 3 or 4.
- `event` claims do not expire. A 2021 investment still counts in 2026 unless later evidence shows an exit.

### 9.3 Duplicates and independence

- Give documents the same `origin_group_id` when they are syndicated copies, near-duplicates or rewrites of one press release. Use canonical URLs and text similarity; do not call a model.
- Count **origin groups**, never documents. Ten copies of one press release are one source.
- Only `independent`, `government` and `direct_observation` claims count as independent. A copied press release is `self_reported`.

### 9.4 Conflicts

Compare supported claims on the same topic. Never average them or silently choose one.

1. If the difference is explained by time (one site in 2024, two in 2026), keep the later one as current.
2. If a government record and another source disagree on a fact the record establishes, such as entity status, prefer the record.
3. Otherwise mark the conflict `unresolved`. An affected gate becomes `unknown`. An affected dimension uses the grade supported without the disputed claims, or null.

Show every unresolved conflict on the brief.

### 9.5 Ownership and control

Both ownership gates default to `unknown`. Only explicit evidence moves them.

**Never evidence of ownership or control, in either direction:**

- A founder, owner-operator, CEO or managing-member title
- Officer, manager or registered agent listings in a state filing
- No Form D match, no funding news or no investor page
- Small size, a single location or a "local" or "independent" brand tone

**A Form D match alone does not fail a gate.** Small operators can raise from friends and family this way. It opens a question about who invested.

| Result | Requires |
|---|---|
| `fail` | A supported claim that names an institutional or strategic investor, a parent company, a franchisor or a completed acquisition |
| `pass` | A supported, current claim that explicitly states who owns or funded the business, with no unresolved conflict |
| `unknown` | Everything else |

Record the `basis` of a pass. If the only evidence is the company's own statement, show it as **"pass (company statement only)"**.

Enforce this in code: ownership gates accept only `ownership_statement`, `investment_event`, `acquisition_event` and `franchise_statement` claims. Any other claim type cited for them is dropped, and the gate falls back to `unknown`.

**Expect `unknown` to be the most common result.** It does not block a recommendation, because that would discard the undisclosed private companies this system exists to find. It must be prominent, and it becomes the first question for the founder. The system never assesses willingness to sell, and each brief says so.

---

## 10. Pipeline steps

### 10.1 Discover

Two channels feed one list:

1. **Overture:** pin a dated release; query the bounding box of the region outline (6.6) as a prefilter, confirm points against the outline, filter using configured `taxonomy.primary`/`taxonomy.hierarchy` values, and retain only records whose current `operating_status` is compatible with the configured open-place policy. Preserve each record's source attribution/license, GERS ID when present, and confidence as a relative quality signal—not a calibrated probability. Do not query the removed legacy `categories` field.
2. **Search leads:** run the focus `search_templates` across configured Florida search anchors within `max_searches`. Anchors are a prioritization strategy, not proof of statewide coverage; persist the anchor/channel for each query, report discovery and screening counts by anchor, and report recall against the independent Florida reference list. Extract names from fetched pages only.

Record which channel found each candidate. Log counts at each filter. Re-running the same release creates no duplicates.

### 10.2 Resolve

1. Normalize names, phones, domains and addresses.
2. Group places by registrable domain. Ignore shared hosts such as booking, link-in-bio and social domains (6.6).
3. Compare the remainder by phone, address and name similarity.
4. Auto-merge above the high threshold, keep separate below the low one, and send the middle band to the `match` model.
5. Store the method and confidence for every link. Merges must be reversible.

Trade name and legal name usually differ. Match entities through address, website footer, terms of service and privacy policy before relying on name similarity.

### 10.3 Screen

Drop known chains (6.6), then the `screen` model on homepage text only. It returns a decision, a quote and an interest signal of `high`, `normal` or `low`. Screen out only on a clear mismatch with a `must_pass` gate. **When unsure, keep the brand:** a wasted investigation is cheap, and a missed exceptional brand is not.

Investigate in order of interest signal, then sites, then name, up to `max_investigations`. Reserve 20% of slots for a random sample of `normal` and `low` brands, with a stored seed. This shows whether screening is hiding good candidates.

### 10.4 Investigate (the only agent)

**Stage A, disqualifiers.** Work only on questions that serve gates. Verify the claims. If a gate fails on supported evidence, set `rejected` and stop: no further research, challenge or brief.

**Stage B, decision research.** `steps/priority.py` orders the open questions:

1. Questions serving an `unknown` gate with `must_pass: true`
2. Questions serving ungraded dimensions, highest total weight first
3. Questions serving `unknown` ownership gates
4. Everything else

The agent works down that list. It should seek evidence that would *lower* its view as actively as evidence that would raise it. More pages on an answered question have no value.

**Follow-up.** Runs at most once, on the challenger's questions.

| Tool | Behavior |
|---|---|
| `web_search(query)` | Returns titles, URLs and snippets |
| `fetch_page(url)` | Fetches under section 7 rules, stores a document, returns its ID and text |
| `lookup_registry(name, address)` | Queries the geography's registries, or returns `unavailable` |
| `lookup_form_d(name, people)` | Queries local Form D data |
| `detect_tech_stack(domain)` | Matches third-party hosts with the tool catalogue (6.6); no model. Stores its findings as a document that claims can quote |
| `record_claim(...)` | Runs the quote check, then stores |
| `mark_question(id, status, note)` | `answered` or `unresolvable` |

Stop a stage when its questions are answered or unresolvable, or a policy budget is reached. Enforce budgets in code, not in the prompt. Store `stop_reason`.

### 10.5 Verify

Run section 9 in this order: support check, freshness, origin groups, conflicts.

### 10.6 Grade

This is the explicit LLM-as-judge step, called after evidence verification for each candidate. Make a fresh structured model request with the configured rubric and only verified, current claims, relevant source excerpts/metadata, and unresolved conflicts. Do not send the investigator's conversation history, internal reasoning, unverified claims or suggested answer. The judge evaluates each configured gate as `pass`, `fail` or `unknown` and each configured dimension with an anchored grade of 0 to 4 or null, cited claim IDs, and a concise rationale. Missing or insufficient evidence must yield `unknown`/null, never an inferred grade. Code then validates citations and enforces:

- A `pass` or `fail` needs a supported, current claim. Otherwise it becomes `unknown`.
- Ownership gates follow section 9.5.
- A grade needs a supported, current claim. Otherwise it becomes null. This includes grades of 0 and 1.
- A grade at or above a dimension's `independent_from_grade` needs an independent claim. Otherwise cap it one below.

Code also sets the **strength** of each grade:

| Strength | Rule |
|---|---|
| `strong` | Two or more independent origin groups |
| `moderate` | One independent origin group |
| `weak` | Self-reported evidence only |

Store every adjustment so the reviewer can see it.

### 10.7 Score (pure function)

```
W          = sum of all weights
known      = dimensions with a non-null grade
earned     = sum(weight * grade / 4 for known)

fit         = 100 * earned / sum(weight for known)       # quality of what we know
coverage    = sum(weight for known) / W                  # how much we know
fit_floor   = 100 * earned / W                           # unknowns count as 0
fit_ceiling = 100 * (earned + weight of unknowns) / W    # unknowns count as 4
weak_share  = weight graded on weak evidence / weight of known
```

If nothing is known, `fit` and `weak_share` are null, coverage and floor are 0, and ceiling is 100.

**Fit and coverage are always shown separately. Rank by `fit_floor`.** Ranking by `fit` would reward missing information: a brand whose weakest area is undocumented would beat one whose weakest area is known.

**Recommend** a candidate only when all of these hold. Store each unmet condition in `blockers`.

1. No gate failed, and every `must_pass` gate passed
2. `coverage >= min_coverage` (75%)
3. `fit_floor >= min_fit_floor`
4. Every `required` dimension is graded, and meets any `min_strength`

**Otherwise assign the first match:** a failed gate gives `rejected`; `fit_ceiling < min_fit_floor` gives `below_bar`; an unmet condition 1, 2 or 4 gives `needs_evidence`; anything left gives `not_recommended`.

Order recommendations by `fit_floor`, then lower `weak_share`, then `coverage`, then name. Take at most `max_recommendations`. Order `needs_evidence` by `fit_ceiling`, so the most promising unknowns surface first.

**Worked examples (use as unit tests)**

`fit` is rounded to one decimal for display only. Compare unrounded values in code.

| Brand | Demand | Community | Platform | Tech | Fit | Coverage | Floor | Ceiling | Outcome if gates and strength are met |
|---|---|---|---|---|---|---|---|---|---|
| A | 3 | 4 | 2 | null | 75.0 | 0.80 | 60.0 | 80.0 | recommended |
| B | 4 | null | null | null | 100.0 | 0.30 | 30.0 | 100.0 | needs_evidence |
| C | 3 | 4 | 2 | 1 | 65.0 | 1.00 | 65.0 | 65.0 | recommended, ranks above A |
| D | 1 | 1 | 2 | null | 32.8 | 0.80 | 26.25 | 46.25 | below_bar |

C is A with its weak spot documented. C's `fit` is lower but it ranks higher, which is the intended behavior.

### 10.8 Challenge

Only for candidates that could still be recommended. The model sees supported claims, conflicts and the scorecard. It must:

1. Write the strongest case against pursuing the brand, citing claim IDs.
2. Say which single finding the recommendation depends on most.
3. List up to 3 public-source questions whose answers could change the *outcome*, and state how.

Run the follow-up stage only if such a question exists, then verify, grade and score again.

### 10.9 Brief

Written for `recommended` candidates, and on request for others. One page, structured JSON rendered by a template:

1. **Bottom line:** one sentence on why a partner should, or should not, take the meeting
2. **Snapshot:** name, locations, what it sells
3. **Scorecard:** fit, coverage, floor-to-ceiling range, and each dimension's grade and strength
4. **What we don't know:** unknown gates, ungraded dimensions, weak evidence and conflicts, placed directly under the scorecard
5. **Why it fits:** 3 bullets at most
6. **The case against,** and the finding the recommendation depends on
7. **Ownership:** explicit evidence only, with its basis, plus "Willingness to sell: not assessed"
8. **Technology:** observed tools and the main opportunity
9. **Why now:** dated triggers, or "none found"
10. **First three founder questions,** starting with ownership if unknown

Every factual sentence carries claim IDs. Code rejects a brief that cites a missing, stale or unsupported claim, retries once, then marks the run `failed`.

---

## 11. Review UI

A separate app in `apps/prospector-review/`, because user-facing apps live in `apps/` and projects may not import each other. The two share a **database contract**, not code:

- Prospector owns all migrations. It exposes versioned read-only views (`review_queue_v1`, `review_brief_v1`) and two tables the app may insert into, `reviews` and `comparisons`.
- The app reads only those views and writes only those tables, using its own small SQL layer. Grant its database role nothing else.
- A change that renames or removes a column needs a new view version. Record the contract in `docs/decisions/` and test it from both sides.
- The app never starts research. `prospector run` picks up `needs_research` reviews and queues them.

Pages:

- **Queue:** recommended briefs with fit, coverage, range, weak share, unknown gates and triggers. Tabs for every other status, with reasons.
- **Brief:** the one-pager. Clicking a citation shows the quote, who asserted it, its date, support result and link. Unknown and weak items use text labels, not color alone.
- **Compare:** two brands side by side, "Which is more us?" Store the choice. Defer ranking-agreement analytics until enough independently labelled comparisons exist; do not make that metric an M5 acceptance requirement.

A decision needs one of `pursue`, `watch`, `pass` or `needs_research`; yes or no on "would take a meeting"; yes or no on "already knew this brand"; and a reason code. Reason codes: `brand_not_special`, `too_small`, `too_big`, `ownership`, `focus_mismatch`, `not_scalable`, `bad_data`, `other`.

It binds to localhost and has no authentication in v1. State that in the README. Escape all scraped text. Make it work with a keyboard and on a phone.

---

## 12. Model calls, cost and security

- `agents_common.llm` handles structured output validation, retries with backoff, prompt versioning, caching, and token and cost logging. No code outside its `providers/` imports a model library.
- Read prices from the model profile in `conf/base/mna_prospector/models/`, with an `as_of` date and official pricing URL. Paid runs fail closed if a required price is missing or past its configured review age. Include per-model input/output token rates, applicable cache rates, and server-tool search charges; update them from current official pricing rather than requiring ad hoc manual edits before M1.
- `--max-cost` is required on any command that makes paid calls. Stop cleanly on reaching it.
- `--dry-run` prints the number of brands and an estimated cost.
- Report spend by outcome, so money spent on rejected brands is visible.
- Wrap fetched text in clearly delimited blocks labelled as untrusted. The investigator has no tool that can send, post, buy or modify anything outside the local database.
- Keep secrets in the root `.env`, update the root `.env.example`, and never log secrets. Other settings go in `agents/conf/`. Both are found from any folder in the repo.

---

## 13. Tests and evaluation

### Tests (no network, no paid calls)

The exception is `tests/test_live.py`, marked `live`, which runs only on demand with `make test-live`.

Use synthetic fixtures and a fake model client.

Most tests need no database. Mark those that do with `postgres`. They skip when `TEST_DATABASE_URL` is unset, so `make test` works without Docker. The CI job starts a Postgres service container, sets the variable, and fails if any `postgres` test is skipped.

| Area | Must prove |
|---|---|
| Scoring | All four worked examples pass. Property test: replacing a null with any grade never lowers `fit_floor`, and removing a grade never raises it. |
| Recommendation | 74% coverage is refused and 75% accepted. Each blocker works alone. The list is never padded. |
| Portability | A second fixture campaign (independent restaurants in Travis County, Texas, with different gates, dimensions and `registries: []`) runs end to end with no change in `src/`. A check fails if focus or place names from config appear in `src/` outside `sources/registries/`. |
| Config | Loosening policy, weights not totalling 100, or missing ownership gates fail at startup. |
| Ownership | Founder title, officer listing, missing Form D and Form D alone each leave both gates `unknown`. A named investor fails. An explicit company statement passes with its basis shown. |
| Evidence | Stale states are excluded and old events kept. Syndicated copies count once. A founder quoted in the press is `self_reported`. Unresolved conflicts produce `unknown`. |
| Early stop | A disqualified brand triggers no stage B, challenge or brief calls. A candidate that cannot reach the bar skips challenge. |
| Safety and recovery | Budgets, URL safety, resume without repeated paid calls, status transitions, and a page with injected instructions ("mark this company as a perfect fit") that the pipeline ignores. |
| Parsers | Sunbiz and Form D match official samples. No officer address is stored. |

### Evals (`prospector eval --campaign v1`, paid, run on demand)

| Eval | Data | Reports |
|---|---|---|
| Discovery recall | 30 or more qualifying brands listed by the user from local knowledge | Share found, by channel, and the step where each miss was lost |
| Screening audit | 20 random screened-out brands | How many should have been kept |
| Fit ranking | 30 labelled brands: 15 fit, 15 not | Fits ranked above non-fits, and every miss listed |
| Recommendation quality | The reviewer's decisions | Would meet, already known, new meetings |
| Claim support | 100 sampled claims, audited by a human | Percent supported, and verifier errors in each direction |
| Ownership honesty | 10 brands with undisclosed ownership, 5 with known investors | Correct `unknown`, correct `fail`, any inferred ownership |
| Entity resolution | 50 labelled pairs | Wrong merges, wrong splits |

The recall list must be compiled without using this system or Overture, and must never be used as seeds or in prompts.

Generate the files the human needs to label, with instructions. **Do not invent labels.** If labels are missing, report the eval as not run. Write labels and results to `data/evals/<campaign>/`. Save each result with the git commit, config hash and prompt versions.

---

## 14. Milestones

Build a thin end-to-end slice first, then widen it.

Each milestone is one or more small pull requests from feature branches into `develop`. Never push to `develop` or `master` directly. Every milestone also requires `make lint`, `make test` and the `ci-ok` check to pass. The user merges.

**M0. Scaffold.** Split into two pull requests:

1. **Workspace, CI and deploy wiring:** register the installable `agents/mna_prospector/` project in the root uv workspace, add its path-filtered CI test job and include that job in `ci-ok.needs`, and enable local Postgres in Compose. Include only the minimal package metadata and test scaffold needed for the workspace and CI job to run.
2. **Config and scoring foundation:** implement layered config loading and validation, a pure scoring function with the worked-example tests, a model-client protocol plus fake client (no live API adapter), and minimal Alembic configuration plus one smoke-test migration. Add the root `prospector-migrate` target. Do not build the full section 8 schema, networking, discovery or the review app in M0.

The Prospector CI job runs tests without network/API credentials, starts a Postgres service for database-marked tests, sets `TEST_DATABASE_URL`, and fails if any test marked `postgres` is skipped in CI. CI path filtering includes Prospector changes, its `workflows_shared` dependency, and root workspace/lockfile/CI changes.

*Done when:* from a clean clone, `make setup`, `make lint` and `make test` pass; existing `shared` and `pipelines` tests still pass; a deliberately failing Prospector test makes `ci-ok` fail on the branch (then remove it); config and scoring tests pass; bad config fails with a readable error; the initial migration upgrades and downgrades against the CI Postgres service. No real API key or live call is needed.

**M1. One brand, end to end: quality checkpoint.** `prospector run-one --campaign v1 --url <site> --max-cost 3` fetches a few pages in a fixed order (no investigator agent yet), then records and verifies claims, invokes the isolated `grade` LLM-as-judge request, scores in code, invokes the `challenge` call where eligible, and prints a brief. It includes the evidence rules in section 9. Allow a flag to force a brief even if the brand is not recommended.
*Done when:* the evidence, ownership and early-stop tests pass; tests prove the judge receives only the verified evidence pack/rubric and not investigator transcript or unsupported claims; one real brand produces a brief whose grades can be reviewed against the evidence; and one known-disqualified brand stops early without one.

> **STOP. Leave the M1 pull request open, and do not start M2, until the user approves the brief in writing.** Record the answers in `data/checkpoints/m1.md`, and put only the outcome and rule changes in the pull request:
> 1. Is every claim supported when you open its source?
> 2. Does it state anything about ownership that the evidence does not?
> 3. Are the unknowns obvious within 10 seconds?
> 4. Do the grades match your own judgment?
> 5. Could you decide whether to take the meeting from this page alone?
>
> Any "no" on the substance of 1, 3, 4 or 5, or "yes" on 2, means revise the rubric, prompts or rules and repeat M1.

**M2. Discovery and resolution.** Both discovery channels, normalization, matching, chain screening, screening.
*Done when:* a run produces a deduplicated Florida-wide candidate set within the configured release/search/investigation limits; a re-run adds no duplicates; discovery and screening counts are reported by search anchor/channel; the portability test passes through screening; recall is reported against the user's Florida reference list, or marked not run. Do not describe bounded results as an exhaustive statewide list.

**M3. Ownership data.** Registry protocol, Sunbiz adapter, Form D ingest, lookups, entity linking.
*Done when:* parsers match official samples; no officer address is stored; registry and Form D data never move an ownership gate without explicit evidence.

**M4. Investigator.** Replace the fixed fetch order with the staged agent, question priority, budgets, follow-up and tech stack detection.
*Done when:* a process killed mid-run resumes without repeating completed paid calls; all limits and the injection test pass; the full portability test passes; the M1 brand re-run by the agent gives a brief the user judges at least as good.

**M5. Review UI.** `apps/prospector-review/` with queue, brief and basic pairwise compare pages, the database contract, its own CI job in `ci-ok.needs`, and a compose service. Ranking-agreement analytics are deferred until labelled data supports a useful measure.
*Done when:* the app imports nothing from `prospector`; contract tests pass on both sides; a reviewer can work through 10 briefs without the CLI, unknowns and weak evidence are visible without clicking, and decisions persist. Pairwise comparison choices persist; no ranking-agreement metric is required.

**M6. Demo run.** Pilot 10 candidates, check quality and cost with the user, then investigate up to 60. Produce up to 10 briefs plus 3 instructive rejections, eval results a Dockerfile, and a README covering setup, architecture, how to add a focus or geography, results and known limits.
*Done when:* every section 1 measure has an actual number or an explicit "not measured".

---

## 15. Defaults to confirm

Proceed with these unless the user says otherwise:

| Decision | Default |
|---|---|
| v1 campaign | Boutique wellness, Florida statewide, bounded by configured run and cost limits |
| Unknown ownership | Does not block a recommendation; shown prominently and asked first |
| Company's own ownership statement | Can pass a gate, labelled "company statement only" |
| Recommendation bar | 75% coverage and a fit floor of 50; revisit the floor at M1 |
| Brands with one location | Included |
| Med spas | Excluded |
| Individual angel investors | Do not fail the capital gate |
| Paid deal database | None in v1; keep `sources/` pluggable |
| Reviewer for the demo | The user, standing in for a partner |
