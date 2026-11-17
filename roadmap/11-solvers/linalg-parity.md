## [ ] Forward parity {#linalg-parity}
Refs: 124

### [x] Forward first {#la-forward .decision}
Refs: 124

Target torch.linalg forward behavior for shapes, dtypes, batching and errors before adding autograd, keeping intentionally different Pythonic contracts explicit.

### [ ] Operation inventory {#la-ledger}
Refs: 124, 219, 228, 216, 217

Pin a PyTorch reference version and enumerate every public torch.linalg operation, overload and precision path with implemented, refused or pending status. Pin torch.linalg plus selected NumPy/SciPy reference operations and attach shape, dtype, error, status and algorithm-scope differences to each individual operation.

Forward parity is coverage of contracts, not a promise to copy NaN defaults or to support every precision on every target.

### [ ] Derived operations {#la-derived}

Build inverse, selected inverse columns, determinant, slogdet and condition/rank estimates from reusable factors with overflow and singularity contracts.

#### [ ] Inverse {#la-inverse}
Depends: #la-reuse
Refs: 124

Compute full or selected inverse columns by solving against explicit identity columns with factor reuse.

#### [ ] Determinants {#la-determinant}
Depends: #la-reuse
Refs: 124

Compute determinant and slogdet from reusable factors with pivot parity and singular/overflow handling.

#### [ ] Condition estimates {#la-condition}
Depends: #la-reuse
Refs: 124

Estimate condition numbers under a documented norm and report the estimator’s limits.

#### [ ] Rank estimates {#la-rank}
Depends: #la-reuse #la-svd
Refs: 124

Estimate numerical rank using a justified threshold tied to matrix scale, dtype and algorithm.

### [ ] Full decompositions {#la-full}

Implement full QR, SVD, symmetric and general eigensolvers with reconstruction, orthogonality and invariant-subspace criteria before claiming parity.

#### [ ] Full QR {#full-qr}
Depends: #decomposition-reproducibility #qr-portable #la-ledger
Refs: 124, 229

Expose full and reduced QR from stable Householder kernels with shape and orthogonality checks. Remove qr-mixed as a prerequisite for ordinary full/reduced QR.

#### [ ] Full SVD {#full-svd-work}
Refs: 124, 231

Implement these bounded slices independently; the final integration gate preserves the existing stable task ID.

##### [ ] SVD outputs {#full-svd-contract}
Depends: #decomposition-reproducibility #la-ledger
Refs: 124, 231

Specify full and thin shapes, singular-value ordering, complex conventions, rank cutoff, degeneracy and nonconvergence before selecting an algorithm.

##### [ ] SVD baseline {#full-svd-adapter}
Depends: #full-svd-contract
Refs: 124, 231

Admit one versioned reference or backend at an exact dtype, shape and target tuple without treating a wrapper as a new krn kernel.

##### [ ] Real SVD {#full-svd-real}
Depends: #qr-portable #full-svd-adapter
Refs: 124, 231

Compute admitted real full and thin decompositions including rectangular and rank-deficient inputs with reconstruction and orthogonality checks.

##### [ ] Complex SVD {#full-svd-complex}
Depends: #complex-arithmetic #full-svd-real
Refs: 124, 231

Extend reconstruction and orthogonality to conjugate complex outputs under the same full and thin contract.

##### [ ] SVD convergence {#full-svd-failures}
Depends: #full-svd-real #full-svd-complex
Refs: 124, 231

Verify bounded convergence failure and invariant-subspace comparisons for repeated singular values without asserting unique singular vectors.

##### [ ] Full SVD {#full-svd .verify}
Depends: #full-svd-contract #full-svd-adapter #full-svd-real #full-svd-complex #full-svd-failures
Refs: 124, 231

Accept full and thin SVD only from the separately qualified contract, baseline, real, complex and convergence cases before native optimization.

#### [ ] Hermitian spectra {#full-hermitian}
Depends: #la-shapes #decomposition-reproducibility #la-ledger
Refs: 124, 228, 219

Implement Hermitian eigensolves with triangle, ordering and repeated-eigenspace contracts. Specify selected triangle, eigenvalue ordering and invariant-subspace acceptance for Hermitian eigensolves before choosing a backend algorithm.

#### [ ] General spectra {#full-general}
Depends: #la-shapes #decomposition-reproducibility #la-ledger
Refs: 124, 232

Implement general eigensolves with complex pairs, non-normality and defective-case diagnostics. Specify complex pairs, balancing, non-normality and defective-case output limits before assigning a general eigensolver implementation.

### [ ] Remaining operations {#la-extended}

Cover LDL and its solve, least squares, pseudoinverse, polar, matrix powers and matrix functions only if present in the pinned inventory and validate each domain separately.

#### [ ] LDL {#extended-ldl}
Depends: #la-ledger
Refs: 124

Implement pivoted LDL factors and solves with explicit block-pivot and inertia conventions.

#### [ ] Least squares {#extended-lstsq}
Depends: #la-qr #la-ledger #full-svd
Refs: 124, 433

Return the minimum-norm least-squares solution under an explicit rank cutoff and admitted driver policy, checking residual, solution norm and nullspace orthogonality; A=\[\[1,1]] and b=\[1] must yield \[0.5,0.5], while a QR-only initial path may refuse rank-deficient inputs rather than return an arbitrary zero-residual solution. Also test rank-deficient A=\[\[1,1],\[2,2]], b=\[1,2] against \[0.5,0.5], separately from the full-row-rank underdetermined case.

#### [ ] Pseudoinverse {#extended-pinv}
Depends: #la-ledger #full-svd
Refs: 124

Implement the Moore–Penrose pseudoinverse with explicit rank cutoff and four identity checks.

#### [ ] Polar {#extended-polar}
Depends: #la-ledger #full-svd
Refs: 124

Implement polar factors with rectangular and rank-deficient conventions from the pinned reference inventory.

#### [ ] Matrix powers {#extended-powers}
Depends: #la-basic-gemm #la-reuse #la-ledger
Refs: 124

Implement integer matrix powers with zero and negative exponent behavior and singularity handling.

#### [ ] Matrix functions {#extended-functions}
Depends: #la-ledger
Refs: 124

Inventory each matrix-function family in the pinned reference and split its domain, algorithm and acceptance tasks before implementation.

### [ ] Autograd boundary {#la-autograd .research}

Reserve factor reuse and transpose/conjugate solves for later gradient rules without treating approximate rounded factors as exact derivatives.

#### [ ] Implicit solves {#grad-solve .research}
Refs: 124

Study implicit solve differentiation through transpose/conjugate solves with separate forward and gradient accuracy requirements.

#### [ ] Factor adjoints {#grad-factors .research}
Refs: 124

Study operation-specific LU, Cholesky and QR adjoints instead of reusing solve gradients for factor outputs.

#### [ ] Spectral derivatives {#grad-spectra .research}
Refs: 124

Specify repeated-spectrum, rank-change and near-singularity restrictions before admitting eigenvalue or SVD gradients.

#### [ ] Framework adapters {#grad-adapters .research}
Refs: 124

Design custom JVP/VJP integration without exposing private runtime state or making forward parity depend on autograd.

### [ ] Batched failure boundary {#solver-batch-failures .contract}
Depends: #error-output-decision #error-group-shape
Refs: 124, 220

Apply the accepted ordinary launch rule when a batch member has an uncaught solver failure: fail completion and invalidate newly returned arrays, while an explicitly separate status-returning API may expose successes only under its own admitted ownership and per-member status contract.
