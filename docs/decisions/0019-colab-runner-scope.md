# 0019. Colab support is an optional, thin runner

Status: accepted

## Context
GPU experiments run on Google Colab through the `colab` command-line tool. The question was
whether to build that into the project.

## Options considered
- No Colab code; document manual steps (error-prone, not reproducible).
- Deep integration (Colab-specific code paths in the library; credentials handled by us).
- A thin, optional runner that only shells out to the `colab` CLI (chosen).

## Decision
`semchange.colab` builds the wheel, asks the `colab` CLI to run a config on a GPU VM and
downloads the run folder. The rest of the package never imports it and has no Colab
dependency; the `colab` CLI is a separate tool the user installs. Authentication stays entirely
inside that tool's own per-user configuration. The project stores, reads and documents no
credentials, and `.gitignore` blocks common credential and service-state file names.

## Consequences
The library runs unchanged on a laptop, a cluster or Colab. GPU runs are reproducible from one
command, and a config is the only thing that differs between local and remote runs.
