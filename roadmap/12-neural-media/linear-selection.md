## [ ] Streaming linear heads {#linear-selection}
Gate: Begin with exhaustive score coverage and declared arithmetic; private manuscript results remain in the lake and public guides use synthetic fixtures.

### [ ] Reuse audit {#head-source-audit .research}
Depends: #topk-oracle

### [ ] Linear top-k {#head-linear-topk}
Depends: #topk-merge #la-basic-gemm #head-source-audit

### [ ] Full normalizer {#head-normalizer}
Depends: #num-softmax-nonfinite #head-linear-topk

### [ ] Head example {#head-fixture}
Depends: #head-linear-topk #head-normalizer

### [ ] Head benchmark {#head-performance .benchmark}
Depends: #bench-qualified-envelope #head-fixture
