# 0020. The workbench is rebuilt lean instead of copied

Status: accepted (refines 0013)

## Context
The original GUI was a 4,400-line single-page app whose data layer was wired to the old
three-assignment folder layout and result file formats.

## Options considered
- Copy it and re-point every path (carries the old structure and many assumptions along).
- Drop the GUI (it exists, is useful for the demo, and was requested to be kept).
- Rebuild it small on top of the new package (chosen).

## Decision
`semchange.ui` is a stdlib `http.server` plus one static page (vanilla JS, inline SVG charts, no
CDN, light/dark). It offers the same capabilities: three-task overview, senses and change by
period, ablations, corpus and error explorer with out-of-fold predictions, and a live Subtask 2
studio. It reads only the committed `reference/` data and the bundled dev dataset, so it works
offline and from an installed wheel. The Assignment-2 retrieval explorer is not carried over; the
retrieval systems are compared in the ablation table instead.

## Consequences
About 600 lines of UI code instead of 4,400, all covered by dispatcher tests (routing, filters,
page limits, static-path traversal, payload limits, input validation). The live studio loads the
encoder lazily and degrades with a clear error when the model files are unavailable.
