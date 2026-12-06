# 0011. Dev data and checksums are committed

Status: accepted

## Context
Reproducibility requires the exact dev files (~0.7 MB).

## Options considered
Download at runtime (no stable public URL known).

## Decision
data/raw/dev/SV/* plus data/MANIFEST.sha256; the README states provenance. Shared-task redistribution terms are unverified.

## Consequences
Open point: confirm terms before any public release.
