## [ ] Heterogeneous storage {#training-mixed-storage}
Gate: An explicit experimental representation does not change default checked arithmetic.

### [ ] Storage semantics {#mixed-representation .research}
Depends: #quant-format #sparse-formats
Refs: 473, 474, 475, 476

### [ ] Typed blocks {#mixed-block-storage}
Depends: #mixed-representation
Refs: 473, 474, 475, 476

### [ ] Sparse exceptions {#mixed-sparse-residual}
Depends: #sparse-ops #mixed-representation
Refs: 473, 474, 475, 476

### [ ] Guarded replay {#mixed-overflow-replay}
Depends: #checked-widening #mixed-sparse-residual
Refs: 473, 474, 475, 476

### [ ] Bounded exceptions {#mixed-capacity}
Depends: #sparse-formats #mixed-overflow-replay
Refs: 473, 474, 475, 476

### [ ] Composite algebra {#mixed-algebra}
Depends: #la-basic-gemm #mixed-sparse-residual
Refs: 473, 474, 475, 476

### [ ] Lost information {#mixed-underflow}
Depends: #fp4-stochastic #mixed-representation
Refs: 473, 474, 475, 476

### [ ] Framework buffers {#mixed-framework}
Depends: #torch-interop-checks #mixed-algebra
Refs: 473, 474, 475, 476

### [ ] Exception cost {#mixed-break-even .benchmark}
Depends: #research-admission #bench-qualified-envelope #mixed-capacity #mixed-framework
Refs: 473, 474, 475, 476
