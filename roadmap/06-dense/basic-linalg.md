## [~] krn.linalg {#basic-linalg}
Refs: 110, 114, 115, 122, 123

### [ ] Dense building blocks {#la-basic}
Refs: 110, 114, 115, 122, 123, 125

Implement batched matmul, vector norms, triangular solves and reusable FP32/FP64 LU and Cholesky factors only on targets supporting the requested type.

#### [ ] Batched products {#la-basic-gemm}
Depends: #la-shapes
Refs: 110, 114, 115, 122, 123, 125

Implement batched matmul under approved batch, stride, dtype and output contracts.

#### [ ] Stable norms {#la-basic-norm}
Depends: #la-shapes
Refs: 110, 114, 115, 122, 123, 125, 218, 219

Implement stable vector norms with declared overflow and underflow behavior. Replace naive sum-of-squares for Euclidean norms with a scaled algorithm and validate extremes using independent higher-precision references.

#### [ ] Triangular solves {#la-basic-trsm-work}
Refs: 110, 114, 115, 122, 123, 125, 216

Implement these bounded slices independently; the final integration gate preserves the existing stable task ID.

##### [ ] Triangular solve contract {#trsm-contract}
Depends: #la-shapes
Refs: 110, 114, 115, 122, 123, 125, 216

Specify side, triangle, transpose, conjugation, unit diagonal, ignored entries and singularity delivery with tiny exact equations.

##### [ ] Lower triangular solve {#trsm-lower}
Depends: #trsm-contract
Refs: 110, 114, 115, 122, 123, 125, 216

Solve real lower-left triangular systems with multiple right-hand sides and verify reconstruction against the original matrix.

##### [ ] Real solve variants {#trsm-real-variants}
Depends: #trsm-lower
Refs: 110, 114, 115, 122, 123, 125, 216

Add upper, right-side, transpose and unit-diagonal forms while proving unused triangle and diagonal entries are not read.

##### [ ] Complex solve variants {#trsm-complex}
Depends: #complex-arithmetic #trsm-real-variants
Refs: 110, 114, 115, 122, 123, 125, 216

Extend admitted triangular solves to complex components with distinct transpose and conjugate-transpose behavior.

##### [ ] Batched triangular solves {#trsm-batches}
Depends: #trsm-complex #trsm-real-batches
Refs: 110, 114, 115, 122, 123, 125, 216

Admit documented batch and positive-stride layouts plus zero-sized systems without changing singularity or output ownership rules.

##### [ ] Triangular solves {#la-basic-trsm .verify}
Depends: #trsm-contract #trsm-lower #trsm-real-variants #trsm-complex #trsm-batches
Refs: 110, 114, 115, 122, 123, 125, 216

Integrate the individually qualified triangular-solve forms and publish only their admitted dtype, flag, shape and target combinations.

#### [ ] LU factors {#la-basic-lu}
Depends: #la-shapes
Refs: 110, 114, 115, 122, 123, 125, 217

Implement partial-pivot LU with reusable factors and singular-pivot diagnostics. Implement one real partial-pivot factorization path with documented permutation convention, per-matrix status and reusable factors before batching and complex variants.

- pivot swap
- singular pivot
- rectangular scope explicit
- multiple RHS reuse

Raise only at a documented synchronization/completion boundary; do not force a host sync merely to imitate a reference error API.

#### [ ] Cholesky factors {#la-basic-cholesky}
Depends: #la-shapes
Refs: 110, 114, 115, 122, 123, 125

Implement reusable Cholesky factors with triangle ownership and non-positive-pivot diagnostics.

### [ ] Shape contract {#la-shapes}
Refs: 110, 114, 115, 122, 123

Specify leading batch broadcasting, vectors versus multiple RHS, empty inputs, strides, conjugation, output ownership and singularity statuses before solver optimization.

### [ ] Reusable factors {#la-reuse}
Depends: #trsm-lower #trsm-real-variants #la-basic-lu #trsm-real-batches
Refs: 110, 114, 115, 122, 123, 217, 216

Solve from reusable partial-pivot LU factors with consistent permutation and transpose/conjugate handling across vector and multiple RHS inputs. Admit the real solve forms independently; complex/conjugate-transpose forms additionally require their complex triangular and factor receipts.

### [ ] Baseline evidence {#la-baseline}
Depends: #bench-pairs #la-reuse
Refs: 110, 114, 115, 122, 123, 125

Compare complete factor-plus-solve and reused-factor workloads with matching dtype, copies, workspace and error tolerance before claiming acceleration.

### [x] Initial libraries {#done-libraries}
Refs: 110, 114, 115, 122, 123

Initial dense and sparse library code exists; this historical check does not establish the planned portable contracts or current hardware evidence.

### [ ] Seeded probes {#random-stream}
Refs: 110, 114, 115, 122, 123

Define a versioned seeded random stream with explicit counter-to-element mapping for block probes and randomized algorithms, separating reproducibility from statistical quality.

### [ ] La reuse cholesky {#la-reuse-cholesky}
Depends: #trsm-lower #trsm-real-variants #la-basic-cholesky #trsm-real-batches
Refs: 95, 216

Solve from reusable Cholesky factors with the selected triangle and conjugation convention, preserving factors across multiple RHS batches. Qualify real factors first; complex conjugate-transpose reuse additionally requires its complex triangular receipt.

### [ ] Complex LU {#la-complex-lu .contract}
Depends: #complex-arithmetic #la-basic-lu #la-reuse
Refs: 110, 114, 115, 122, 123, 125, 217

Extend the admitted real pivoted LU and reusable solve handle to complex components, applying pivots consistently and checking conjugate-transpose solves, singularity and reconstruction before contour solvers use it.

### [ ] Reusable pivoted LU {#lesson-4-1}
Depends: #la-basic-trsm #la-basic-lu #la-reuse
Refs: 95

Publish a focused planned lesson after its APIs are admitted.

- Input: A=\[\[0,2],\[1,3]], X=\[\[1,2],\[2,-1]], B=A@X=\[\[4,-2],\[7,-1]].
- Expected: One reused factorization solves both RHS columns to X within the declared FP32 bound; verify the documented permutation convention with factor reconstruction, not a guessed pivot-vector representation.
- Failure: A=\[\[1,2],\[2,4]] must return/raise declared singular status at the chosen completion boundary.
- Resolve before implementation: Permutation representation and completion-time error delivery must be settled; solver remains planned.

### [ ] Real batches {#trsm-real-batches .contract}
Depends: #layout-algebra #trsm-real-variants
Refs: 110, 114, 115, 122, 123, 125, 216

Qualify batched real triangular solves over admitted positive-stride layouts and zero-sized systems without waiting for complex arithmetic.
