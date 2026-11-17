## [ ] Sampling {#serving-sampling}
Gate: Distributional correctness differs from exact request replay.

### [ ] Token selection {#serve-token-selection}
Depends: #random-stream #serve-version-seal #serve-numerical-receipts
Refs: 284

Implement argmax and admitted top-k/top-p sampling with explicit tie order, NaN behavior, filtering order and probability normalization.

- Exact fixtures cover ties and impossible distributions; statistical tests use justified sample sizes rather than requiring identical native token streams.

### [ ] Random streams {#serve-random-streams}
Depends: #serve-token-selection
Refs: 284, 297

Define random streams by stable logical stream identity and element position when batch-position invariance is requested, keeping application request IDs outside the primitive API.
