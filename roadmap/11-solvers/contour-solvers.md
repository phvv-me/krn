## [ ] krn.linalg.contour — Sakurai–Sugiura {#contour-solvers}
Gate: Requires complex types, dense/sparse operators, shifted solves, orthogonalization, small eigensolvers and numerical diagnostics.
Refs: 137, 138, 139, 140, 141, 142

### [ ] Sakurai–Sugiura {#la-contour}
Refs: 46

Build shifted solves, contour quadrature, moments and eigenpair extraction as separate tasks.

#### [ ] Eigenpair validation {#la-contour-cases}
Refs: 137, 138, 139, 140, 141, 142, 46, 9

Check residuals, convergence, missing/spurious eigenpairs and repeated/clustered eigenvalues on known problems.

#### [ ] Target precision {#la-target-fit}
Refs: 137, 138, 139, 140, 141, 142, 46

Evaluate the f64 requirement early. Lower precision on Apple cannot silently stand in for a requested f64 algorithm.

### [ ] Choose the first solver {#ss-contract .contract}
Refs: 70

Implement SS–Rayleigh–Ritz within the declared Hermitian/SPD scope and retain SS–Hankel as a separately evaluated alternative.

#### [ ] Define results {#ss-result}
Refs: 137, 138, 139, 140, 141, 142, 70, 228

Eigenvalues, vectors/subspaces, residuals, convergence diagnostics and inclusion/completeness status. Small residuals alone do not prove every eigenvalue was found. Return original-space residuals, solve failures, accepted rank, inclusion classification and a separate completeness state for every admitted contour solve.

#### [ ] Bound scope {#ss-scope}
Refs: 137, 138, 139, 140, 141, 142, 70

Start SS–Rayleigh–Ritz with real symmetric or complex Hermitian A and positive-definite B, including B=I; treat general nonsymmetric pencils, singular B and infinite eigenvalues as separately gated extensions.

#### [ ] Expose useful controls {#ss-controls}
Refs: 137, 138, 139, 140, 141, 142, 70

Region, quadrature accuracy, block size, moment count, rank threshold, residual tolerance and memory/solve budgets. Hide launch tuning below the algorithm API.

### [ ] Complete foundations {#ss-foundation}
Refs: 70

Missing factorizations must be visible dependencies.

#### [ ] Complex arithmetic {#ss-complex}
Depends: #api-numbers #complex-arithmetic
Refs: 137, 138, 139, 140, 141, 142, 70

Products, division, conjugation and exceptional values; complex64/complex128 target capabilities. Float64 availability limits the latter.

#### [ ] Shifted solves {#ss-factor}
Refs: 95, 96

Pivoted LU, triangular solves and multiple RHS. Reuse a factorization within each shift; sparse solves require ordering/fill budgets or preconditioners.

##### [ ] Dense shifts {#ss-dense-factor}
Depends: #la-reuse #la-complex-lu #ss-scope #ss-complex
Refs: 137, 138, 139, 140, 141, 142, 70, 95, 96

Adapt reusable complex LU and triangular solves to shifted dense operators with factor reuse per node.

##### [ ] Sparse shifts {#ss-sparse-factor}
Depends: #sparse-direct #sparse-complex #ss-scope #ss-complex
Refs: 137, 138, 139, 140, 141, 142, 70, 95, 96

Adapt complex sparse products and reusable sparse factors to shifted operators with explicit fill and workspace limits.

#### [ ] Stable small problems {#ss-small}
Depends: #la-svd #la-small-hermitian #ss-complex
Refs: 137, 138, 139, 140, 141, 142, 70, 95, 96, 228

Rank-revealing SVD/QR and reduced standard/generalized eigensolves. Reuse proven implementations behind explicit contracts; retain independent references. Admit one rank-revealing basis method and a small generalized Hermitian eigensolver before requiring additional QR or general-eigen algorithms.

#### [ ] Mixed precision {#ss-refine}
Depends: #refine-gmres #ss-solves
Refs: 137, 138, 139, 140, 141, 142, 70, 132, 227

Refine shifted solves using residuals against the original operator and promote only under an explicit adaptive policy, reporting failure without promotion in fixed-precision runs. Separate dense shifted refinement from sparse shifted refinement so dense contour verification does not wait for sparse direct factors.

### [ ] Build the pipeline {#ss-pipeline}
Refs: 70

Independent stages compose one solver.

#### [ ] Contour and quadrature {#ss-nodes}
Refs: 137, 138, 139, 140, 141, 142, 70, 214

Generate nodes/weights with normalized coordinates, orientation and scaling. Conjugate symmetry is valid only when operators and contour justify it. Specify one circle or ellipse contour with positive orientation, normalized coordinates and complex dz weights before adding custom contours.

- analytic integral of1/z
- orientation reversal
- empty contour region
- boundary root excluded/ambiguous

Real fixed_quad rules may supply sampling infrastructure but do not directly supply the complex contour Jacobian.

#### [ ] Probe subspace {#ss-probes}
Depends: #random-stream #ss-controls
Refs: 137, 138, 139, 140, 141, 142, 70

Use seeded block probes with configurable width and oversampling, explaining why a scalar probe cannot recover full repeated-eigenvalue multiplicity.

#### [ ] Solve shifts {#ss-solves}
Depends: #ss-result #ss-dense-factor #ss-nodes #ss-probes
Refs: 137, 138, 139, 140, 141, 142, 70, 227, 216

Solve (z B − A) X = B V for each quadrature node using reusable shifted factors and block probes; B=I is an explicit fast path, and each solve records its original-system residual. Use complex LU for nonreal shifts even when A and B are Hermitian, retaining factors per quadrature node and residuals against the original shifted operator.

zB-A is generally not Hermitian when z is nonreal; ordinary Cholesky/CG cannot be substituted based only on original A/B symmetry.

#### [ ] Accumulate moments {#ss-moments}
Depends: #acc-rounding #ss-solves
Refs: 137, 138, 139, 140, 141, 142, 70, 197

Accumulate block moments with ζj=(zj−γ)/ρ and quadrature weights approximating dz/(2πi), recording node order, scaling and accumulator precision. Separate per-node moment contributions from their final reduction and record order or tree plus accumulator type for the requested reproducibility policy.

- different completion order
- same recorded tree
- explicit dtype/acc
- resume exactly once

Completion-order accumulation is native nondeterminism unless fixed tree/order imposed.

Define S_k = Σ\_j w_j ζ\_j^k X_j for k=0…moment_count−1 and concatenate \[S_0 S_1 … S\_(moment_count−1)] before rank extraction, recording the node scaling and weight convention.

#### [ ] Project {#ss-project}

Extract a rank-revealing basis from block moments, form Qᴴ A Q and Qᴴ B Q and solve the reduced generalized problem without assuming the projected B is identity.

##### [ ] Moment rank {#ss-rank}
Depends: #ss-small #ss-moments
Refs: 137, 138, 139, 140, 141, 142, 70

Extract a rank-revealing basis from block moments with a recorded singular-value threshold.

##### [ ] Projected matrices {#ss-projected}
Depends: #ss-small #ss-moments #ss-rank
Refs: 137, 138, 139, 140, 141, 142, 70

Form Qᴴ A Q and Qᴴ B Q with explicit accumulation and Hermitian error checks.

##### [ ] Reduced solve {#ss-reduced}
Depends: #ss-small #ss-moments #ss-projected
Refs: 137, 138, 139, 140, 141, 142, 70

Solve the small generalized Hermitian problem and report rank or definiteness failures.

##### [ ] Vector recovery {#ss-recover}
Depends: #ss-small #ss-moments #ss-reduced
Refs: 137, 138, 139, 140, 141, 142, 70

Recover original-space eigenvectors and normalize them under the declared B inner product.

#### [ ] Filter and adapt {#ss-filter}
Depends: #ss-rank #ss-projected #ss-reduced #ss-recover #ss-residual-contract
Refs: 137, 138, 139, 140, 141, 142, 70

Use contour membership, residual and spurious-mode criteria. Increase resources under a hard budget; report boundary/completeness ambiguity.

### [ ] Prove the method {#ss-cases}
Refs: 70

Small independent dense eigensolutions first, then SLEPc CISS comparisons.

#### [ ] Known spectra {#ss-spectrum}
Depends: #ss-filter
Refs: 137, 138, 139, 140, 141, 142, 70

Check empty regions, one root, clustered and repeated real eigenvalues, complex Hermitian inputs and conjugate quadrature nodes; compare invariant subspaces for degeneracy, leaving nonreal eigenpair tests to an explicitly admitted nonsymmetric extension.

#### [ ] Difficult operators {#ss-difficult}
Depends: #ss-filter
Refs: 137, 138, 139, 140, 141, 142, 70

Test nearly singular shifts and eigenvalues near/on the contour within the Hermitian/SPD scope, rejecting nonsymmetric and defective inputs through the unsupported-scope path.

#### [ ] Check equations {#ss-residual}
Depends: #ss-filter
Refs: 137, 138, 139, 140, 141, 142, 70

Document norm-scaled ||Ax−λBx||, shifted-solve residuals and rank sensitivity. Vary probes and quadrature independently.

#### [ ] Measure tradeoffs {#ss-precision}
Depends: #ss-refine #ss-residual
Refs: 137, 138, 139, 140, 141, 142, 70

Complex64, mixed refinement and complex128 where supported; time-to-validated-solution, peak memory and solve work, not GEMM throughput alone.

### [ ] Scale after correctness {#ss-scale}
Refs: 70

Parallelize contour nodes before one factorization.

#### [ ] Budget storage {#ss-memory}
Refs: 137, 138, 139, 140, 141, 142, 70

Factorization fill, RHS blocks, moments and scratch. Stream moment accumulation when retaining every X_j is too costly.

#### [ ] Checkpoint nodes {#ss-resume}
Depends: #ss-moments #ss-memory
Refs: 137, 138, 139, 140, 141, 142, 70, 220

Checkpoint interrupted runs on owned devices using input, contour, probe, precision and node identities and apply each completed contribution exactly once. Checkpoint node identities and contributions independently of a distributed-memory implementation, then add multi-device transport as a separate execution adapter.

#### [ ] Prove the final goal {#ss-exit}
Depends: #ss-spectrum #ss-difficult #ss-precision #ss-resume #example-9-4
Refs: 137, 138, 139, 140, 141, 142, 70, 96

Publish correctness limits, completeness evidence and cost for dense/sparse problems. Fast primitives alone do not complete this milestone.

### [ ] z-Pares {#audit-zpares .research}
Refs: 137, 138, 139, 140, 141, 142

Locate licensed historical sources if available and distinguish the documented Trilinos/Belos implementation from unverified language or release claims.

### [ ] Residual contract {#ss-residual-contract}
Refs: 137, 138, 139, 140, 141, 142, 228, 70

Define normalized generalized eigenpair residuals against original A and B, boundary classification and acceptance thresholds before filtering candidates. Define scale-normalized generalized residuals and B-orthogonality with behavior for zero norms, ill-conditioned B and repeated eigenspaces.

- B=I
- SPD ill-conditioned B
- repeated eigenvalues compared as subspaces
- original A/B retained

### [ ] Generalized contour shifts are complex {#lesson-9-11}
Depends: #ss-solves #ss-reduced #ss-residual-contract
Refs: 96

Publish a focused planned lesson after its APIs are admitted.

- Input: A=diag(2,6), B=diag(1,2); circle center 2.5 radius .75; probe V=I.
- Expected: Known eigenvalues 2 and 3; B-normalized eigenvectors e1 and e2/sqrt(2), up to signs/phases. At nonreal z, solution of (zB-A)X=BV is diag(1/(z-2),1/(z-3)); validate each solve and original-pencil residuals.
- Failure: Reject B=diag(1,-1) from the initial SPD-pencil contract; do not use Cholesky on complex zB-A simply because A/B are Hermitian.
- Resolve before implementation: Initial Hermitian/SPD scope already specified; complex solve and B-normalization implementation remain planned.

### [ ] One probe misses repeated multiplicity {#lesson-9-12}
Depends: #ss-result #ss-probes #ss-moments #ss-rank
Refs: 96

Publish a focused planned lesson after its APIs are admitted.

- Input: A=diag(1,1,3), B=I; circle center 1 radius .25; first V=\[1,1,1]ᵀ then V=\[e1,e2].
- Expected: The exact contour projector is diag(1,1,0); applying it to one probe spans at most one direction of the repeated eigenspace. Two independent probes span both directions. Finite quadrature can retain outside-spectrum leakage and higher numerical rank; compare recovered subspace, quadrature error and completeness separately.
- Failure: A tiny residual for the single recovered eigenvector must not report complete recovery of multiplicity two.
- Resolve before implementation: Explicit user-supplied probes or pinned seed/probe fixture needed; completeness must remain separate from convergence.
