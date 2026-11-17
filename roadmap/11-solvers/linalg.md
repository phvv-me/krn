## [ ] krn.linalg — Dense sparse and mixed precision {#linalg}
Gate: Requires M4 reusable dense factors and triangular solves, complex arithmetic where needed and independent residual evaluation; sparse branches alone depend on M7.

### [ ] Tile Cholesky and triangular solve {#linalg-tile-factor}
Home: `krn.linalg` (#lang-linalg-home). Depends: #la-basic-cholesky #trsm-contract #tile-refusal. Refs: 95, 216

Do: `cholesky(a)` and `solve_triangular(factor, b, transpose=...)` on one tile of at most 32 by 32, one thread block, typed `Tile[f32, L[2]]` and written as `@kernel` functions beside `tril_half_diagonal`. Their bodies were placeholders (CONTRIBUTING rule 44), so they were removed from `src/krn/linalg` on 2026-11-12, and a non-positive pivot must not come back as a silent NaN. The planned item is [example 627](../../examples/planned/627_dense_factor_and_solve_a_tile.md).

Verified by a scratch prototype outside the package (Apple M4 Pro, float32 against NumPy in float64): Cholesky at sizes 1, 5, 7, 13 and 32 within 9e-7 absolute; an SPD matrix of condition 1e4 (size 24) factors within 8e-7 and reconstructs `L L^T` to 1.5e-8; forward and transpose solves at sizes 1 to 32 with 1 to 7 right-hand sides within 2e-7 relative. Both are masked column sweeps built from tile arithmetic, `arange`, `where`, masked sums and `transpose()`, so the portable body already exists.

Missing: the refusal. `#la-basic-cholesky` names non-positive-pivot diagnostics and `#trsm-contract` names singularity delivery, both raised at a completion boundary. Without one, the functions return NaN from the first bad pivot on, which CONTRIBUTING principle 5 forbids. See #tile-refusal for the primitive.

Lowering plan: the portable masked sweep on every target. On NVIDIA, cuSolverDx's block potrf and trsm may serve tiles in shared memory where the target admits the block size, with a named refusal otherwise; the portable sweep stays the reference. Apple uses the portable sweep only.

Acceptance: `tests/integration/test_linalg_tile_factor.py` on every `krn.devices()` device, against `numpy.linalg.cholesky` and `numpy.linalg.solve` in float64: sizes 1, 5, 7, 13 and 32; the condition-1e4 SPD case with its stated tolerance; `transpose=True`; a non-SPD matrix refused by name at its pivot; a zero diagonal refused by name naming `solve_triangular`. Example 627 moves to `examples/working` when the refusal lands.

#### [ ] Tile refusal primitive {#tile-refusal}
Do: a user-level masked raise over a tile condition: each element that fails raises a named error, reported by the lane that owns it, at the completion boundary (`device.sync()`), naming the function and the failing element.

Missing today: `assert` takes one scalar u1 and refuses a tile condition ("a statement's condition takes one scalar u1 ... select per element with where(mask, a, b)"); a tile reduces to a scalar only in forms the capture does not admit for rank 2; `fragment()` needs the tile's elements to fill a 32-lane warp ("a warp layout needs the tile's 1 elements to fill the warp's 32 lanes"). The IR already has `Raise(cond=...)` (`compiler/ir.py`), which `capture.py`'s `failure` builds only for generated checks such as the row checks of `checks.py`; no user spelling reaches it.

Lowering plan: expose the existing masked raise as one spelling in the frontend, with the capture change in its own method so the operation tables stay untouched, and let each target report the error through the same completion path it uses for the existing row checks.

Acceptance: a `tests/integration` case with a 3 by 3 tile where one diagonal entry is non-positive raises naming the function at `device.sync()` on every device, and a fully valid tile runs clean. It is first exercised by the refusal cases of #linalg-tile-factor.

### [ ] LU and solves {#la-lu}
Depends: #la-basic-lu #precision-update #precision-pivot
Refs: 124, 126, 128

Extend the M4 LU factorization to stage-selectable precision while retaining pivot and reusable-factor contracts.

### [ ] Iterative refinement {#la-refine}

Specify low-precision factorization, higher-precision residuals, convergence criteria and explicit fallback/refusal.

#### [ ] Classical correction {#refine-classical}
Depends: #la-basic-trsm #la-reuse #precision-stages #precision-error #precision-failure-contract
Refs: 125, 126, 128, 132, 133

Implement classical refinement with reusable factors and independently recomputed original-system residuals.

#### [ ] GMRES correction {#refine-gmres}
Depends: #la-basic-trsm #la-reuse #sparse-gmres #sparse-operator #precision-stages #precision-error #precision-failure-contract
Refs: 125, 126, 128, 132, 133, 226

Implement restarted GMRES refinement with explicit preconditioner, Krylov and residual precision and bounded iteration memory. Reuse the admitted operator and GMRES contracts for correction equations while defining preconditioner, Krylov and residual precisions independently.

### [ ] Solver building blocks {#la-extend}

Expose small reusable solver contracts before implementing advanced algorithms. Start with tested vendor/library adapters where suitable; each adapter must report precision, layout and failure behavior.

#### [ ] Cholesky {#la-cholesky}
Depends: #la-basic-cholesky #precision-update #precision-spd
Refs: 95

Extend the M4 Cholesky factorization with stage-selectable updates and symmetry-preserving scaling.

#### [ ] Pivoted QR {#la-qr}
Depends: #qr-portable
Refs: 97

Implement column-pivoted rank-revealing QR using the blocked QR kernels with an explicit permutation and rank threshold.

#### [ ] SVD {#la-svd}
Depends: #la-basic-gemm
Refs: 98

Implement bounded small projected SVD with rank thresholds, complex support and nonconvergence diagnostics for contour and randomized methods.

#### [ ] Small eigensystems {#la-eigen}
Depends: #la-basic-gemm
Refs: 99

Support reduced standard/generalized problems with residual diagnostics. Do not replace a general operator with a Hermitian solver. Infinite eigenvalues and singular pencils remain explicitly scoped.

### [ ] Other math libraries {#la-dispatch}
Refs: 219

Add FFT, random-number and sorting dispatch when a real workflow needs them; verify selected and composed paths under one interface. Keep FFT, random generation and sorting as separate scoped operations with consumer-driven dependencies and per-operation references.

torch.linalg is only an inventory boundary here; attach actual FFT/RNG/sort docs before any implementation, because none of these shares a single algorithmic contract.

### [ ] Decomposition reproducibility {#decomposition-reproducibility}
Refs: 229, 231, 232

Specify whether repeatability applies to a fixed algorithm's raw factors while cross-target accuracy compares reconstructed operators and invariant subspaces rather than canonical vector signs or phases.

- QR sign choices
- SVD repeated singular values
- eigenvector phase
- degenerate eigenspaces

Portable bit identity for general decompositions is not obtained merely by choosing deterministic reductions.

### [ ] La small hermitian {#la-small-hermitian}
Depends: #la-basic-gemm #la-basic-cholesky #la-shapes #decomposition-reproducibility
Refs: 228

Admit one bounded small Hermitian generalized eigensolver with SPD B, explicit selected triangle, B-normalized vectors and original-pencil residual checks.

### [ ] Calibration algebra and conditioning {#la-calibration-gram}
Depends: #la-basic-gemm #la-cholesky
Refs: 535, 536, 538

Provide a reusable blocked Gram update for calibration activations X (samples by input channels): accumulate XᵀX over token chunks, specify accumulator precision and handle a short final chunk. Compare to host float64 on zero, duplicated, nearly collinear and unevenly scaled columns. Record symmetry error, peak workspace and the error as accumulation order changes. For curvature-based pruning experiments, expose the damping policy and use Cholesky factors and triangular solves for the required inverse actions. Verify the true residual against the damped system and report factorization failure on singular undamped input. Until the device factorization gate passes, label host calibration explicitly and benchmark it separately from inference. Reuse the existing pivoted QR and randomized SVD tracks for rank diagnostics on ill-conditioned fixtures.
