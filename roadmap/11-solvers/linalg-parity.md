## [ ] Forward parity {#linalg-parity}
Refs: 124

### [x] Forward first {#la-forward .decision}
Refs: 124

### [ ] Operation inventory {#la-ledger}
Refs: 124, 219, 228, 216, 217

### [ ] Derived operations {#la-derived}

Build inverse, selected inverse columns, determinant, slogdet and condition/rank estimates from reusable factors with overflow and singularity contracts.

#### [ ] Inverse {#la-inverse}
Depends: #la-reuse
Refs: 124

#### [ ] Determinants {#la-determinant}
Depends: #la-reuse
Refs: 124

#### [ ] Condition estimates {#la-condition}
Depends: #la-reuse
Refs: 124

#### [ ] Rank estimates {#la-rank}
Depends: #la-reuse #la-svd
Refs: 124

### [ ] Full decompositions {#la-full}

Implement full QR, SVD, symmetric and general eigensolvers with reconstruction, orthogonality and invariant-subspace criteria before claiming parity.

#### [ ] Full QR {#full-qr}
Depends: #decomposition-reproducibility #qr-portable #la-ledger
Refs: 124, 229

#### [ ] Full SVD {#full-svd-work}
Refs: 124, 231

##### [ ] SVD outputs {#full-svd-contract}
Depends: #decomposition-reproducibility #la-ledger
Refs: 124, 231

##### [ ] SVD baseline {#full-svd-adapter}
Depends: #full-svd-contract
Refs: 124, 231

##### [ ] Real SVD {#full-svd-real}
Depends: #qr-portable #full-svd-adapter
Refs: 124, 231

##### [ ] Complex SVD {#full-svd-complex}
Depends: #complex-arithmetic #full-svd-real
Refs: 124, 231

##### [ ] SVD convergence {#full-svd-failures}
Depends: #full-svd-real #full-svd-complex
Refs: 124, 231

##### [ ] Full SVD {#full-svd .verify}
Depends: #full-svd-contract #full-svd-adapter #full-svd-real #full-svd-complex #full-svd-failures
Refs: 124, 231

#### [ ] Hermitian spectra {#full-hermitian}
Depends: #la-shapes #decomposition-reproducibility #la-ledger
Refs: 124, 228, 219

#### [ ] General spectra {#full-general}
Depends: #la-shapes #decomposition-reproducibility #la-ledger
Refs: 124, 232

### [ ] Remaining operations {#la-extended}

Cover LDL and its solve, least squares, pseudoinverse, polar, matrix powers and matrix functions only if present in the pinned inventory and validate each domain separately.

#### [ ] LDL {#extended-ldl}
Depends: #la-ledger
Refs: 124

#### [ ] Least squares {#extended-lstsq}
Depends: #la-qr #la-ledger #full-svd
Refs: 124, 433

#### [ ] Pseudoinverse {#extended-pinv}
Depends: #la-ledger #full-svd
Refs: 124

#### [ ] Polar {#extended-polar}
Depends: #la-ledger #full-svd
Refs: 124

#### [ ] Matrix powers {#extended-powers}
Depends: #la-basic-gemm #la-reuse #la-ledger
Refs: 124

#### [ ] Matrix functions {#extended-functions}
Depends: #la-ledger
Refs: 124

### [ ] Autograd boundary {#la-autograd .research}

Reserve factor reuse and transpose/conjugate solves for later gradient rules without treating approximate rounded factors as exact derivatives.

#### [ ] Implicit solves {#grad-solve .research}
Refs: 124

#### [ ] Factor adjoints {#grad-factors .research}
Refs: 124

#### [ ] Spectral derivatives {#grad-spectra .research}
Refs: 124

#### [ ] Framework adapters {#grad-adapters .research}
Refs: 124

### [ ] Batched failure boundary {#solver-batch-failures .contract}
Depends: #error-output-decision #error-group-shape
Refs: 124, 220
