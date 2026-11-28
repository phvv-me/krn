## [ ] krn.sparse {#sparse}
Refs: 110, 116, 117

### [ ] Formats {#sparse-formats}
Refs: 110, 116, 117, 223

### [ ] Sparse products {#sparse-ops}
Depends: #sparse-formats
Refs: 110, 116, 117

### [ ] Analysis reuse {#sparse-analysis}
Depends: #sparse-formats
Refs: 110, 116, 117

### [ ] Iterative solvers {#sparse-krylov}

Implement CG for SPD operators and restarted GMRES for general operators with residuals against the original matrix and bounded memory.

#### [ ] Conjugate gradients {#sparse-cg}
Depends: #sparse-ops #sparse-operator
Refs: 110, 116, 117, 225

#### [ ] Restarted GMRES {#sparse-gmres}
Depends: #sparse-operator
Refs: 110, 116, 117, 226

### [ ] Preconditioners {#sparse-preconditioners}

Provide diagonal and incomplete-factor preconditioners with explicit breakdown and setup-versus-iteration costs.

#### [ ] Jacobi {#sparse-jacobi}
Depends: #sparse-formats #sparse-operator
Refs: 110, 116, 117, 225, 226

#### [ ] Incomplete LU {#sparse-ilu}
Depends: #sparse-analysis #sparse-operator
Refs: 110, 116, 117, 227, 226

### [ ] Sparse solves {#la-sparse-solve}
Refs: 100

#### [ ] Symbolic factors {#sparse-symbolic}
Depends: #sparse-analysis
Refs: 110, 116, 117, 100

#### [ ] Numeric factors {#sparse-numeric-work}
Refs: 110, 116, 117, 100, 227

##### [ ] Sparse LU adapter {#sparse-numeric-adapter}
Depends: #sparse-formats #sparse-analysis
Refs: 110, 116, 117, 100, 227

##### [ ] Real sparse factors {#sparse-numeric-real}
Depends: #sparse-symbolic #sparse-numeric-adapter
Refs: 110, 116, 117, 100, 227

##### [ ] Complex sparse factors {#sparse-numeric-complex}
Depends: #complex-arithmetic #sparse-numeric-real
Refs: 110, 116, 117, 100, 227

##### [ ] Sparse factor limits {#sparse-numeric-bounds}
Depends: #sparse-numeric-real #sparse-numeric-complex
Refs: 110, 116, 117, 100, 227

##### [ ] Numeric factors {#sparse-numeric .verify}
Depends: #sparse-numeric-adapter #sparse-numeric-real #sparse-numeric-complex #sparse-numeric-bounds
Refs: 110, 116, 117, 100, 227

#### [ ] Direct solves {#sparse-direct}
Depends: #sparse-analysis #sparse-numeric
Refs: 110, 116, 117, 100

### [ ] Sparse primitives {#perf-sparse}
Depends: #bench-sync #bench-warm #bench-build-clean #bench-first-result #bench-build-incremental #bench-throughput #bench-pairs #bench-distributions #bench-memory-regimes #bench-fair #bench-vendor-costs #bench-source-size #bench-artifact-size #bench-maintenance #sparse-ops
Refs: 110, 116, 117, 223

### [ ] Complex products {#sparse-complex}
Depends: #sparse-ops
Refs: 110, 116, 117

### [ ] Sparse race audit {#sparse-race-audit}
Refs: 110, 116, 117, 224, 223

### [ ] Sparse operator {#sparse-operator}
Refs: 110, 116, 117, 225, 226

### [ ] Duplicates and empty sparse rows {#lesson-7-7}
Depends: #sparse-formats #sparse-ops
Refs: 259

### [ ] CG success and breakdown {#lesson-7-8}
Depends: #sparse-cg #sparse-jacobi #sparse-operator
Refs: 225

### [ ] Pruned linear weights and 2:4 execution {#sparse-pruned-linear}
Depends: #sparse-formats #sparse-ops #la-basic-gemm
Refs: 537, 538
