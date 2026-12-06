# 0004. CPU torch locally, Colab's CUDA torch remotely

Status: accepted

## Context
The CUDA wheel is ~2 GB and is useless on this machine; Colab VMs already ship CUDA torch.

## Options considered
Always install default torch from PyPI.

## Decision
`[tool.uv.sources]` points torch at the PyTorch CPU index for local sync. On Colab the wheel is installed with pip, which accepts the preinstalled torch.

## Consequences
Local sync is fast; GPU runs use the VM's own build.
