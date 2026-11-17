## [ ] Mixed precision {#solver-precision}
Refs: 110, 114, 115, 122, 125, 126, 128, 129, 130, 131, 132, 133, 134

### [ ] Stage policy {#precision-stages}
Refs: 110, 114, 115, 122, 125, 126, 128, 129, 130, 131, 132, 133, 134

Separate state, panel, triangular, product operand, accumulation, output, residual and orthogonalization precision using flat typed options and operation-level overrides. Separate input storage, panel arithmetic, update operand quantization, product/accumulator precision, factor storage, residual precision and result dtype in one fixed-policy record.

- explicit dtype/acc mismatch honored
- unsupported hardware combination errors
- rounding step recorded
- no unreported promotion

### [ ] Prepared operands {#precision-prepare}
Depends: #quant-format #precision-stages
Refs: 110, 114, 115, 122, 125, 126, 128, 129, 130, 131, 132, 133, 134

Reuse prepared operands only while source values, pivot permutation, scales and layout remain unchanged, invalidating or transforming them after each affected update or row swap.

### [ ] Scaling {#precision-scales}
Depends: #precision-stages
Refs: 110, 114, 115, 122, 125, 126, 128, 129, 130, 131, 132, 133, 134, 143, 144, 145

Support tensor and block scaling only where admitted, apply reduction-block scales to each partial product and distinguish shared batch scales from per-matrix scales.

### [ ] Scaled update {#precision-update}
Depends: #runner-probe #precision-prepare #precision-scales #precision-fp8 #precision-error
Refs: 110, 114, 115, 122, 125, 126, 128, 129, 130, 131, 132, 133, 134, 143, 144, 145

Prototype FP8 products through nvmath with FP32 state first, then measure an explicit FP64-state path reporting any FP32 scratch product and separate FP64 addition.

### [ ] Packed formats {#precision-format}

Validate NVFP4 and MXFP8 packing, block scales, alignment, edge blocks and target architecture instead of treating formats as simple casts.

#### [ ] FP8 formats {#precision-fp8}
Depends: #quant-format #precision-scales
Refs: 110, 114, 115, 122, 125, 126, 128, 129, 130, 131, 132, 133, 134, 143, 144, 145

Validate ordinary FP8 type combinations, reconstruction scales, alignment and target support independently of block formats.

#### [ ] MXFP8 layout {#precision-mxfp8}
Depends: #quant-format #precision-scales
Refs: 110, 114, 115, 122, 125, 126, 128, 129, 130, 131, 132, 133, 134

Validate MXFP8 block scales, packing, alignment, edge blocks and target support.

#### [ ] NVFP4 layout {#precision-nvfp4}
Depends: #quant-format #precision-scales
Refs: 110, 114, 115, 122, 125, 126, 128, 129, 130, 131, 132, 133, 134, 144, 146

Validate NVFP4 packed values, block scale layout, edge blocks and exact target architecture.

### [ ] Error separation {#precision-error}
Refs: 110, 114, 115, 122, 125, 126, 128, 129, 130, 131, 132, 133, 134

Measure error against original operands and reconstructed quantized operands separately to isolate quantization from product arithmetic.

### [ ] Pivoting {#precision-pivot}
Depends: #la-basic-lu #precision-prepare
Refs: 110, 114, 115, 122, 125, 126, 128, 129, 130, 131, 132, 133, 134

Apply partial-pivot LU row swaps to the entire required panel, trailing matrix and prior factors rather than copying benchmark no-pivot assumptions.

### [ ] SPD preservation {#precision-spd}
Depends: #la-basic-cholesky
Refs: 110, 114, 115, 122, 125, 126, 128, 129, 130, 131, 132, 133, 134

Use symmetry-preserving equilibration for Cholesky and report lost positive definiteness without hidden diagonal regularization.

### [ ] Refinement {#precision-refine}
Depends: #precision-error #precision-pivot
Refs: 110, 114, 115, 122, 125, 126, 128, 129, 130, 131, 132, 133, 134

Report backward error, forward error when known, factor residual, convergence and stagnation while retaining the original matrix for residual evaluation.

### [ ] Failure policy {#precision-fallback}
Depends: #precision-refine
Refs: 110, 114, 115, 122, 125, 126, 128, 129, 130, 131, 132, 133, 134

Keep fixed-precision experiments free of silent fallback and record every explicitly requested adaptive promotion with its cause and realized precision.

### [ ] Multiple RHS {#precision-rhs}
Depends: #precision-refine #refine-gmres
Refs: 110, 114, 115, 122, 125, 126, 128, 129, 130, 131, 132, 133, 134

Start restarted GMRES refinement per RHS with shared factors and batched products, reserving true block GMRES for a separately validated algorithm.

### [ ] Plan reuse {#precision-cache}
Depends: #specialization-budget #precision-update
Refs: 110, 114, 115, 122, 125, 126, 128, 129, 130, 131, 132, 133, 134

Distinguish execution plans from prepared values and key reuse by architecture, toolchain/library, algorithm, shape, layout, workspace, numerical policy and input mutation identity.

### [ ] Source audit {#precision-audit .research}

Pin and inspect OpenMxP, MAGMA, ECRC and NVIDIA samples for licenses, no-pivot assumptions, zero-tolerance selectors and actual executed precision before adapting them.

#### [ ] OpenMxP {#audit-openmxp .research}
Refs: 110, 114, 115, 122, 125, 126, 128, 129, 130, 131, 132, 133, 134

Inspect benchmark matrix generation and no-pivot FP16 update paths without labeling them NVIDIA’s closed FP8 solver.

#### [ ] ECRC Cholesky {#audit-ecrc .research}
Refs: 110, 114, 115, 122, 125, 126, 128, 129, 130, 131, 132, 133, 134

Recheck the reported zero-tolerance selector, plain casts and FP32 scratch product for FP64 destinations at a pinned revision and instrument the precision actually executed.

#### [ ] MAGMA and SLATE {#audit-refinement .research}
Refs: 110, 114, 115, 122, 125, 126, 128, 129, 130, 131, 132, 133, 134

Trace pivot handling, convergence, fallback and multiple-RHS restrictions in inspectable solver source before choosing a baseline.

### [ ] Algorithm sketch {#precision-pseudocode}
Refs: 110, 114, 115, 122, 125, 126, 128, 129, 130, 131, 132, 133, 134

Keep orchestration readable while each operation carries an explicit precision contract.

```python
# Algorithm sketch — proposed operations, not executable API.
for panel, trailing in block_columns(A):
    factor = factor_panel(panel, dtype=panel_dtype)
    values, scales = prepare(factor, dtype=update_dtype)
    update(trailing, values, scales, acc=acc_dtype)
x = solve_factors(factors, b)
r = residual(original_A, x, b, dtype=residual_dtype)
```

### [ ] Quantization recipes {#quant-recipe}
Refs: 110, 114, 115, 122, 125, 126, 128, 129, 130, 131, 132, 133, 134

Separate storage formats from scale-selection, rounding and operand-role recipes, recording orientation-dependent quantization and stochastic-rounding requirements.

### [ ] Failure contract {#precision-failure-contract}
Refs: 110, 114, 115, 122, 125, 126, 128, 129, 130, 131, 132, 133, 134

Define fixed-precision failure and explicitly requested adaptive promotion before solver implementation, including singularity, overflow, stagnation and nonconvergence outcomes.

### [ ] Solution improves while factors stay approximate {#lesson-8-9}
Depends: #la-reuse #precision-error #refine-classical
Refs: 132

Publish a focused planned lesson after its APIs are admitted.

- Input: Original A=\[\[4,1],\[1,3]], b=\[6,7]; deliberately factor approximation M=\[\[4,1],\[1,2.75]] once.
- Expected: Exact x=\[1,2]. Solving M x0=b gives \[0.95,2.2]; residual against original A is \[0,-0.55]. One classical correction with M gives x1=\[1.005,1.98] and residual \[0,0.055]. Factor approximation error A-M remains unchanged. These rational results are mathematical references with floating tolerances.
- Failure: Fixed budget or stagnation returns explicit nonconvergence without replacing factors or promoting precision silently.
- Resolve before implementation: A supplied approximate-factor workflow must be supported; this controlled perturbation is not evidence of a particular FP8 quantizer's error.

### [ ] Repeated singular values define a subspace {#lesson-8-10}
Depends: #la-svd #decomposition-reproducibility
Refs: 231

Publish a focused planned lesson after its APIs are admitted.

- Input: A=diag(3,3,1), select leading rank 2.
- Expected: Singular values \[3,3,1]; leading projector U2 U2ᴴ≈diag(1,1,0); reconstruction and orthogonality pass. Rotated/sign-flipped bases inside the first two coordinates are equally valid. Rank-2 truncation spectral error=1.
- Failure: Comparing individual first/second singular vectors must not be used as a failure criterion; a rank-1 cut through the repeated singular value has no unique leading projector.
- Resolve before implementation: Subspace tolerance and repeated-spectrum comparison contract; no raw cross-device vector identity promise.
