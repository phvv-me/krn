## [ ] Async head blocks {#streamed-heads}
Gate: Add async movement only after the synchronous exhaustive head is correct.

### [ ] Weight pipeline {#head-async-weights}
Depends: #execution-model #async-drain-ownership #head-linear-topk
Refs: 458, 288

Double-buffer admitted host or device weight blocks with explicit ownership and completion, comparing to the same resident exact head without overlapping writes to score or candidate buffers.

### [ ] Pipeline benefit {#head-async-evidence .benchmark}
Depends: #bench-qualified-envelope #head-async-weights
Refs: 458, 288

Measure transfer, compute, overlap and peak staging memory separately for the streamed head, retaining a synchronous path and refusing unsupported transport capabilities.
