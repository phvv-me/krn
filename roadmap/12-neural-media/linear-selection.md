## [ ] Streaming linear heads {#linear-selection}
Gate: Begin with exhaustive score coverage and declared arithmetic; private manuscript results remain in the lake and public guides use synthetic fixtures.

### [ ] Reuse audit {#head-source-audit .research}
Depends: #topk-oracle
Refs: 457, 458, 460

### [ ] Linear top-k {#head-linear-topk}
Depends: #topk-merge #la-basic-gemm #head-source-audit
Refs: 457, 460, 288

### [ ] Full normalizer {#head-normalizer}
Depends: #num-softmax-nonfinite #head-linear-topk
Refs: 314, 333

### [ ] Head example {#head-fixture}
Depends: #head-linear-topk #head-normalizer
Refs: 457, 459

### [ ] Head benchmark {#head-performance .benchmark}
Depends: #bench-qualified-envelope #head-fixture
Refs: 458, 460
