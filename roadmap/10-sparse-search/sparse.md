## [ ] krn.sparse {#sparse}
Refs: 110, 116, 117

### [ ] Formats {#sparse-formats}
Refs: 110, 116, 117, 223

Define COO and CSR ownership, index widths, sortedness, duplicates and empty rows before adding format conversions. Validate CSR bounds and index widths while declaring sortedness, duplicate coalescing order and explicit-zero preservation separately.

- nonmonotone indptr
- terminal nnz mismatch
- out-of-range index
- duplicates
- empty rows
- u32 overflow

### [ ] Sparse products {#sparse-ops}
Depends: #sparse-formats
Refs: 110, 116, 117

Implement SpMV and SpMM with explicit accumulation order and tolerance for duplicates and high-contention rows.

### [ ] Analysis reuse {#sparse-analysis}
Depends: #sparse-formats
Refs: 110, 116, 117

Separate symbolic sparsity analysis from numeric values and invalidate cached plans when structure changes.

### [ ] Iterative solvers {#sparse-krylov}

Implement CG for SPD operators and restarted GMRES for general operators with residuals against the original matrix and bounded memory.

#### [ ] Conjugate gradients {#sparse-cg}
Depends: #sparse-ops #sparse-operator
Refs: 110, 116, 117, 225

Implement bounded-memory CG for declared SPD operators with independently recomputed residuals and explicit breakdown. Implement CG for declared Hermitian positive-definite operators with true-residual convergence, finite budgets and explicit breakdown status.

- b=0
- exact initial solution
- indefinite refusal/breakdown
- complex Hermitian
- preconditioner not SPD

#### [ ] Restarted GMRES {#sparse-gmres}
Depends: #sparse-operator
Refs: 110, 116, 117, 226

Implement restarted GMRES with a bounded basis, specified orthogonalization, true-residual stopping and stagnation status. Define restart-cycle versus inner-iteration budgets, left or right preconditioning and true-residual acceptance before implementing restarted GMRES.

- happy breakdown
- stagnation
- poorly scaled RHS
- restart boundary
- complex arithmetic

The minimized preconditioned residual is not itself the final original-system acceptance test.

Keep the restarted matrix-free Krylov core independent of CSR storage; its sparse adapter is qualified separately.

### [ ] Preconditioners {#sparse-preconditioners}

Provide diagonal and incomplete-factor preconditioners with explicit breakdown and setup-versus-iteration costs.

#### [ ] Jacobi {#sparse-jacobi}
Depends: #sparse-formats #sparse-operator
Refs: 110, 116, 117, 225, 226

Implement diagonal preconditioning with zero-diagonal diagnostics and separate setup cost. Implement an independently reusable diagonal preconditioner with dtype and zero-diagonal policy before coupling it to CG or GMRES.

#### [ ] Incomplete LU {#sparse-ilu}
Depends: #sparse-analysis #sparse-operator
Refs: 110, 116, 117, 227, 226

Implement ILU with explicit fill policy, pivot treatment, breakdown and reusable symbolic analysis. Specify one incomplete-factorization policy and reusable solve application with fill, pivots and breakdown before implementing it.

### [ ] Sparse solves {#la-sparse-solve}
Refs: 100

Separate symbolic analysis, factorization and solve reuse. Bound fill and workspace; for iterative solves expose preconditioner, convergence and stagnation. Reuse across different shifts requires proof, not matching shapes.

#### [ ] Symbolic factors {#sparse-symbolic}
Depends: #sparse-analysis
Refs: 110, 116, 117, 100

Expose reusable symbolic analysis keyed by sparse structure.

#### [ ] Numeric factors {#sparse-numeric-work}
Refs: 110, 116, 117, 100, 227

Implement these bounded slices independently; the final integration gate preserves the existing stable task ID.

##### [ ] Sparse LU adapter {#sparse-numeric-adapter}
Depends: #sparse-formats #sparse-analysis
Refs: 110, 116, 117, 100, 227

Pin one admitted sparse LU implementation and declare its format, ordering, pivot, index-width and workspace contracts before binding it.

##### [ ] Real sparse factors {#sparse-numeric-real}
Depends: #sparse-symbolic #sparse-numeric-adapter
Refs: 110, 116, 117, 100, 227

Factor real sparse values using a reusable symbolic plan and check permutation-aware reconstruction against the original matrix.

##### [ ] Complex sparse factors {#sparse-numeric-complex}
Depends: #complex-arithmetic #sparse-numeric-real
Refs: 110, 116, 117, 100, 227

Extend numeric factors and their solve ABI to admitted complex values with explicit transpose and conjugation semantics.

##### [ ] Sparse factor limits {#sparse-numeric-bounds}
Depends: #sparse-numeric-real #sparse-numeric-complex
Refs: 110, 116, 117, 100, 227

Exercise fill and workspace ceilings plus allocation and factorization failure without publishing apparently usable factors.

##### [ ] Numeric factors {#sparse-numeric .verify}
Depends: #sparse-numeric-adapter #sparse-numeric-real #sparse-numeric-complex #sparse-numeric-bounds
Refs: 110, 116, 117, 100, 227

Accept sparse numeric factorization from separate adapter, real, complex and resource-bound receipts; CPU reference results do not establish portable GPU execution.

#### [ ] Direct solves {#sparse-direct}
Depends: #sparse-analysis #sparse-numeric
Refs: 110, 116, 117, 100

Solve from sparse numeric factors and invalidate them when values change.

### [ ] Sparse primitives {#perf-sparse}
Depends: #bench-sync #bench-warm #bench-build-clean #bench-first-result #bench-build-incremental #bench-throughput #bench-pairs #bench-distributions #bench-memory-regimes #bench-fair #bench-vendor-costs #bench-source-size #bench-artifact-size #bench-maintenance #sparse-ops
Refs: 110, 116, 117, 223

Benchmark implemented SpMV/SpMM against matched vendor paths using the same format, dtype, duplicate semantics and conversion accounting. Benchmark the admitted SpMV or SpMM path only after its correctness receipt using matching format, duplicate semantics and conversion accounting.

### [ ] Complex products {#sparse-complex}
Depends: #sparse-ops
Refs: 110, 116, 117

Implement complex sparse products and conjugation under the same structural and accumulation contracts as real sparse operations.

### [ ] Sparse race audit {#sparse-race-audit}
Refs: 110, 116, 117, 224, 223

Remove dependence on concurrent same-address initialization in warp-owned SpMV and prove one writer owns every output store.

The source finding identifies a race risk for later target-specific validation, not a reproduced runtime failure.

### [ ] Sparse operator {#sparse-operator}
Refs: 110, 116, 117, 225, 226

Define a typed matrix-free operator with shape, dtype, matvec, optional adjoint and explicit output lifetime before attaching iterative solvers.

### [ ] Duplicates and empty sparse rows {#lesson-7-7}
Depends: #sparse-formats #sparse-ops
Refs: 259

Publish a focused planned lesson after its APIs are admitted.

- Input: 3x3 COO entries (0,1,2),(0,1,3),(2,0,4),(2,2,0); x=\[1,2,3].
- Expected: With summed duplicates and preserved explicit zeros: indptr=\[0,1,1,3], indices=\[1,0,2], data=\[5,4,0]; SpMV=\[10,0,4]. Eliminating explicit zeros is a distinct requested transform.
- Failure: Index 3 for a 3-column matrix and nonmonotone indptr fail validation; separately show duplicate FP sums need the declared accumulation order.
- Resolve before implementation: Duplicate coalescing and explicit-zero policy must be stated; proposed example explicitly selects preservation.

### [ ] CG success and breakdown {#lesson-7-8}
Depends: #sparse-cg #sparse-jacobi #sparse-operator
Refs: 225

Publish a focused planned lesson after its APIs are admitted.

- Input: A=diag(1,4), b=\[1,4], x0=\[0,0]; Jacobi inverse preconditioner=diag(1,1/4).
- Expected: Exact solution \[1,1]. Jacobi-preconditioned CG converges in one ideal-arithmetic iteration; assert true residual tolerance in floating point, not universal iteration count. Report setup separately.
- Failure: With no preconditioner, A=diag(1,-1), b=\[1,1], x0=0 gives first pᵀAp=0: report breakdown without division by zero; do not interpret this example as a general SPD certificate.
- Resolve before implementation: Breakdown/status contract and true-residual acceptance must be ready.

### [ ] Pruned linear weights and 2:4 execution {#sparse-pruned-linear}
Depends: #sparse-formats #sparse-ops #la-basic-gemm
Refs: 537, 538

Use a dense projection and fixed calibration activations. First compare magnitude pruning with Wanda's per-row activation-weighted scores; next compare SparseGPT with damped curvature and compensation for removed weights. Fix the seed, selected axis and tie rule. Report unstructured and 2:4 results separately. For a 2:4 block retain exactly two positions per four along the contraction dimension, including explicit mask metadata when a retained value is zero. Reject invalid masks and specify padding or refusal for incomplete groups.

Keep a dense masked oracle, an explicit sparse representation and a target-specific execution route. Check reconstructed coordinates and values before measuring SpMM. Include index bytes, packing time, irregular rows, batch size and density crossover against dense GEMV/GEMM. Capture the chosen lowering; claim hardware acceleration only on the tested target. Compare pruning alone, quantization alone and both orders of composition on held-out inputs before adopting a sparse quantized artifact.
