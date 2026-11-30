## [ ] Heterogeneous storage {#training-mixed-storage}
Gate: An explicit experimental representation does not change default checked arithmetic.

### [ ] Storage semantics {#mixed-representation .research}
Depends: #quant-format #sparse-formats

### [ ] Typed blocks {#mixed-block-storage}
Depends: #mixed-representation

### [ ] Sparse exceptions {#mixed-sparse-residual}
Depends: #sparse-ops #mixed-representation

### [ ] Guarded replay {#mixed-overflow-replay}
Depends: #checked-widening #mixed-sparse-residual

### [ ] Bounded exceptions {#mixed-capacity}
Depends: #sparse-formats #mixed-overflow-replay

### [ ] Composite algebra {#mixed-algebra}
Depends: #la-basic-gemm #mixed-sparse-residual

### [ ] Lost information {#mixed-underflow}
Depends: #fp4-stochastic #mixed-representation

### [ ] Framework buffers {#mixed-framework}
Depends: #torch-interop-checks #mixed-algebra

### [ ] Exception cost {#mixed-break-even .benchmark}
Depends: #research-admission #bench-qualified-envelope #mixed-capacity #mixed-framework
