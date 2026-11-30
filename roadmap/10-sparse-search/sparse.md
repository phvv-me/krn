## [ ] krn.sparse {#sparse}

### [ ] Formats {#sparse-formats}

### [ ] Sparse products {#sparse-ops}
Depends: #sparse-formats

### [ ] Analysis reuse {#sparse-analysis}
Depends: #sparse-formats

### [ ] Iterative solvers {#sparse-krylov}

Implement CG for SPD operators and restarted GMRES for general operators with residuals against the original matrix and bounded memory.

#### [ ] Conjugate gradients {#sparse-cg}
Depends: #sparse-ops #sparse-operator

#### [ ] Restarted GMRES {#sparse-gmres}
Depends: #sparse-operator

### [ ] Preconditioners {#sparse-preconditioners}

Provide diagonal and incomplete-factor preconditioners with explicit breakdown and setup-versus-iteration costs.

#### [ ] Jacobi {#sparse-jacobi}
Depends: #sparse-formats #sparse-operator

#### [ ] Incomplete LU {#sparse-ilu}
Depends: #sparse-analysis #sparse-operator

### [ ] Sparse solves {#la-sparse-solve}

#### [ ] Symbolic factors {#sparse-symbolic}
Depends: #sparse-analysis

#### [ ] Numeric factors {#sparse-numeric-work}

##### [ ] Sparse LU adapter {#sparse-numeric-adapter}
Depends: #sparse-formats #sparse-analysis

##### [ ] Real sparse factors {#sparse-numeric-real}
Depends: #sparse-symbolic #sparse-numeric-adapter

##### [ ] Complex sparse factors {#sparse-numeric-complex}
Depends: #complex-arithmetic #sparse-numeric-real

##### [ ] Sparse factor limits {#sparse-numeric-bounds}
Depends: #sparse-numeric-real #sparse-numeric-complex

##### [ ] Numeric factors {#sparse-numeric .verify}
Depends: #sparse-numeric-adapter #sparse-numeric-real #sparse-numeric-complex #sparse-numeric-bounds

#### [ ] Direct solves {#sparse-direct}
Depends: #sparse-analysis #sparse-numeric

### [ ] Sparse primitives {#perf-sparse}
Depends: #bench-sync #bench-warm #bench-build-clean #bench-first-result #bench-build-incremental #bench-throughput #bench-pairs #bench-distributions #bench-memory-regimes #bench-fair #bench-vendor-costs #bench-source-size #bench-artifact-size #bench-maintenance #sparse-ops

### [ ] Complex products {#sparse-complex}
Depends: #sparse-ops

### [ ] Sparse race audit {#sparse-race-audit}

### [ ] Sparse operator {#sparse-operator}

### [ ] Duplicates and empty sparse rows {#lesson-7-7}
Depends: #sparse-formats #sparse-ops

### [ ] CG success and breakdown {#lesson-7-8}
Depends: #sparse-cg #sparse-jacobi #sparse-operator

### [ ] Pruned linear weights and 2:4 execution {#sparse-pruned-linear}
Depends: #sparse-formats #sparse-ops #la-basic-gemm
