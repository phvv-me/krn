## [ ] krn.la — Dense sparse and mixed precision {#linalg}
Gate: Requires M4 reusable dense factors and triangular solves, complex arithmetic where needed and independent residual evaluation; sparse branches alone depend on M7.

### [ ] Tile Cholesky and triangular solve {#linalg-tile-factor}
Home: `krn.la` (#lang-linalg-home). Depends: #la-basic-cholesky #trsm-contract #tile-refusal. Refs: 95, 216

#### [ ] Tile refusal primitive {#tile-refusal}
Do: a user-level masked raise over a tile condition: each element that fails raises a named error, reported by the lane that owns it, at the completion boundary (`device.sync()`), naming the function and the failing element.

### [ ] LU and solves {#la-lu}
Depends: #la-basic-lu #precision-update #precision-pivot
Refs: 124, 126, 128

### [ ] Iterative refinement {#la-refine}

Specify low-precision factorization, higher-precision residuals, convergence criteria and explicit fallback/refusal.

#### [ ] Classical correction {#refine-classical}
Depends: #la-basic-trsm #la-reuse #precision-stages #precision-error #precision-failure-contract
Refs: 125, 126, 128, 132, 133

#### [ ] GMRES correction {#refine-gmres}
Depends: #la-basic-trsm #la-reuse #sparse-gmres #sparse-operator #precision-stages #precision-error #precision-failure-contract
Refs: 125, 126, 128, 132, 133, 226

### [ ] Solver building blocks {#la-extend}

Expose small reusable solver contracts before implementing advanced algorithms. Start with tested vendor/library adapters where suitable; each adapter must report precision, layout and failure behavior.

#### [ ] Cholesky {#la-cholesky}
Depends: #la-basic-cholesky #precision-update #precision-spd
Refs: 95

#### [ ] Pivoted QR {#la-qr}
Depends: #qr-portable
Refs: 97

#### [ ] SVD {#la-svd}
Depends: #la-basic-gemm
Refs: 98

#### [ ] Small eigensystems {#la-eigen}
Depends: #la-basic-gemm
Refs: 99

### [ ] Other math libraries {#la-dispatch}
Refs: 219

### [ ] Decomposition reproducibility {#decomposition-reproducibility}
Refs: 229, 231, 232

### [ ] La small hermitian {#la-small-hermitian}
Depends: #la-basic-gemm #la-basic-cholesky #la-shapes #decomposition-reproducibility
Refs: 228

### [ ] Calibration algebra and conditioning {#la-calibration-gram}
Depends: #la-basic-gemm #la-cholesky
Refs: 535, 536, 538
