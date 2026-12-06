# 0008. Content-addressed per-usage feature cache

Status: accepted

## Context
The old cache was keyed by (word, sentence_id) in places and could serve stale vectors when the text changed.

## Options considered
One monolithic .npz per dataset.

## Decision
Key = sha256(text, start, end, encoder revision, pooling spec). Stored as shards under .cache/features/.

## Consequences
Stale entries are impossible by construction; any subset of usages reuses cached rows.
