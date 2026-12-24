# 0005: Prospector reference data is derived, not committed

## Context

The first version kept a franchise list, a shared-host list, website tool signatures and a map outline of Florida in the repository. Such lists go stale, cover one place and one sector, and mix data with code.

## Decision

`prospector sync` derives this data from public sources and stores it in the database.

| Data | Source |
|---|---|
| Region outline | Overture Maps `division_area`, the same release as the places |
| Chains, shared hosts | Counts of Overture listings per website, in the region and 8 degrees around it |
| Website tools | The open webappanalyzer catalogue, read when syncing and not redistributed |

Config keeps the choices an owner makes: thresholds, taxonomy values, search terms and towns to search from, sites never to fetch, budgets. Model prices also stay in config, with their source and review date, because the provider has no price API.

## Consequences

- A new region or sector needs no lists. The same rules find its chains.
- On Florida data, 177 of the 221 brands that the old list dropped are still dropped, plus 117 that it missed. The other 44 are mostly small chains and franchisees with unrelated websites, and are left to the home-page check.
- A business with its own website is dropped by name only if that website begins like the chain's and the name is the chain's, alone or followed by the business's town. When unsure, it is kept.
- Data synced from a local Overture file is marked as such. Commands warn about it, and a `sync` without that path replaces it.
- Matching by name can still drop an independent business without a website that has a chain's exact name.
- The catalogue does not know a few tools that the old signatures named: Mariana Tek, WellnessLiving, Toast, Tock, Attentive and Meta Pixel.
- The margin of 8 degrees keeps the scan small enough for a laptop. A chain with few locations near the region is missed.
- `prospector sync` must run once before other commands. `prospect` runs it by itself.
