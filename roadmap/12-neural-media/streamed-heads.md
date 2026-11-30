## [ ] Async head blocks {#streamed-heads}
Gate: Add async movement only after the synchronous exhaustive head is correct.

### [ ] Weight pipeline {#head-async-weights}
Depends: #execution-model #async-drain-ownership #head-linear-topk

### [ ] Pipeline benefit {#head-async-evidence .benchmark}
Depends: #bench-qualified-envelope #head-async-weights
