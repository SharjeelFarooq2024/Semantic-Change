# 0006. YAML configs validated by pydantic

Status: accepted

## Context
Settings were scattered across JSON files and hard-coded constants.

## Options considered
Hydra (overkill); plain dataclasses (no validation).

## Decision
YAML files in configs/ parsed into pydantic models. Every run stores its fully resolved config.

## Consequences
Invalid or missing settings fail at load time, and runs are reproducible from the saved config.
