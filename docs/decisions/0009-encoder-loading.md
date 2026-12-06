# 0009. Standard from_pretrained with a pinned revision and hash check

Status: accepted

## Context
The old repo hand-rolled a memmap safetensors loader to fit 8 GB Windows machines.

## Options considered
Port the custom loader.

## Decision
transformers from_pretrained(revision=PINNED_SHA), verify sha256 of weight files, fp32 by default.

## Consequences
Less code to maintain; CPU/GPU both supported. Memory-saving tricks are not needed on Colab.
