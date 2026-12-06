# 0001. uv + hatchling + src layout, Python >=3.11

Status: accepted

## Context
The old repo had no installable package (sys.path hacks, vendored deps) and was pinned to Python 3.10/Windows.

## Options considered
Poetry (not installed, no benefit over uv); setuptools (more config); flat layout (accidental imports from repo root).

## Decision
uv (installed locally, fast, builds wheels, manages Pythons) with hatchling as build backend and a src layout. requires-python >=3.11; develop on 3.11 (3.11.17).

## Consequences
uv.lock pins the dev environment; the wheel declares loose lower bounds. Reproduction numbers are checked by parity tests, not by pinning the 2024-era stack.
