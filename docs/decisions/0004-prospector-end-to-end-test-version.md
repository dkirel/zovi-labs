# 0004: Prospector end-to-end test version

## Context

[0003](0003-prospector-milestone-boundaries.md) and the Prospector spec build one milestone at a time, and stop after M1 until the user approves a brief. The user then asked for a version they can test and demo, whose success criterion is a set of qualified leads with their information, rationale and brief. One milestone cannot produce that: a set of leads needs discovery (M2) and the investigator (M4).

## Decision

Build the parts of M1, M2 and M4 that produce the lead list in one pull request, and leave out what the list does not need.

- **Left out:** business registries and Form D (M3), the review UI (M5), evals, the Docker image and tracing (M6), and browser rendering of JavaScript pages.
- **Added:** `prospector report`, which writes the list as HTML, CSV and JSON. The spec has no such export. It stands in for the review UI and can be dropped once that exists.
- **Unchanged:** the evidence, scoring, budget and safety rules. The human review of a real brief is still due, and quality claims wait for it.

Smaller choices that the spec leaves open or that differ from it:

- Pages on one registrable domain count as one origin. Two articles in one newspaper are not two independent sources.
- Origins are computed when evidence is read, so `documents` has no `origin_group_id` column.
- Outside the simplified state outline, a place is kept within 2.5 km if its address names the state. Otherwise barrier islands and piers are lost.
- A domain whose listings mostly have unrelated names is treated as a shared host. On Florida data this found 61 booking tools, site builders and similar hosts that no fixed list named.
- A timed-out model call is never retried automatically, because it may have been billed.

## Consequences

- The pull request is much larger than the "small pull requests" rule intends.
- Ownership stays `unknown` more often than it will with registries. The report says that they were not checked.
- Prompts and thresholds are untested against real pages until the first live run, so expect to tune them.
