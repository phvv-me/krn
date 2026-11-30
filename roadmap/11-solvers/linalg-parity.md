## [ ] Forward parity {#linalg-parity}

### [x] Forward first {#la-forward .decision}

### [ ] Operation inventory {#la-ledger}

### [ ] Derived operations {#la-derived}

Build inverse, selected inverse columns, determinant, slogdet and condition/rank estimates from reusable factors with overflow and singularity contracts.

#### [ ] Inverse {#la-inverse}
Depends: #la-reuse

#### [ ] Determinants {#la-determinant}
Depends: #la-reuse

#### [ ] Condition estimates {#la-condition}
Depends: #la-reuse

#### [ ] Rank estimates {#la-rank}
Depends: #la-reuse #la-svd

### [ ] Full decompositions {#la-full}

Implement full QR, SVD, symmetric and general eigensolvers with reconstruction, orthogonality and invariant-subspace criteria before claiming parity.

#### [ ] Full QR {#full-qr}
Depends: #decomposition-reproducibility #qr-portable #la-ledger

#### [ ] Full SVD {#full-svd-work}

##### [ ] SVD outputs {#full-svd-contract}
Depends: #decomposition-reproducibility #la-ledger

##### [ ] SVD baseline {#full-svd-adapter}
Depends: #full-svd-contract

##### [ ] Real SVD {#full-svd-real}
Depends: #qr-portable #full-svd-adapter

##### [ ] Complex SVD {#full-svd-complex}
Depends: #complex-arithmetic #full-svd-real

##### [ ] SVD convergence {#full-svd-failures}
Depends: #full-svd-real #full-svd-complex

##### [ ] Full SVD {#full-svd .verify}
Depends: #full-svd-contract #full-svd-adapter #full-svd-real #full-svd-complex #full-svd-failures

#### [ ] Hermitian spectra {#full-hermitian}
Depends: #la-shapes #decomposition-reproducibility #la-ledger

#### [ ] General spectra {#full-general}
Depends: #la-shapes #decomposition-reproducibility #la-ledger

### [ ] Remaining operations {#la-extended}

Cover LDL and its solve, least squares, pseudoinverse, polar, matrix powers and matrix functions only if present in the pinned inventory and validate each domain separately.

#### [ ] LDL {#extended-ldl}
Depends: #la-ledger

#### [ ] Least squares {#extended-lstsq}
Depends: #la-qr #la-ledger #full-svd

#### [ ] Pseudoinverse {#extended-pinv}
Depends: #la-ledger #full-svd

#### [ ] Polar {#extended-polar}
Depends: #la-ledger #full-svd

#### [ ] Matrix powers {#extended-powers}
Depends: #la-basic-gemm #la-reuse #la-ledger

#### [ ] Matrix functions {#extended-functions}
Depends: #la-ledger

### [ ] Autograd boundary {#la-autograd .research}

Reserve factor reuse and transpose/conjugate solves for later gradient rules without treating approximate rounded factors as exact derivatives.

#### [ ] Implicit solves {#grad-solve .research}

#### [ ] Factor adjoints {#grad-factors .research}

#### [ ] Spectral derivatives {#grad-spectra .research}

#### [ ] Framework adapters {#grad-adapters .research}

### [ ] Batched failure boundary {#solver-batch-failures .contract}
Depends: #error-output-decision #error-group-shape
