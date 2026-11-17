## [ ] Precision experiments {#training-fp4}
Gate: Record storage, arithmetic, accumulators, outputs, gradients, master weights, optimizer state and scaling separately.

### [ ] Precision ledger {#fp4-precision-ledger}
Depends: #acc-defaults #quant-format
Refs: 500, 501, 494

Record operand storage, GEMM input, accumulator, output, master parameter, gradient accumulation, moment, scale and communication precision separately for every training stage.

- Case: A reported NVFP4 linear layer may use FP4 operands, FP32 accumulation and BF16 output while optimizer weights/gradients/moments remain FP32.
- Failure: Reject an 'all-FP4' claim supported only by FP4 GEMM inputs or by simulated arithmetic on a device without that native mode.

### [ ] NVFP4 baseline {#fp4-training-baseline}
Depends: #torch-interop-checks #precision-scales #fp4-precision-ledger #fp4-surrogate-gradient
Refs: 500, 501

Build a simplified linear-layer diagnostic with explicitly nearest-rounded FP4 GEMM operands and the declared higher-precision accumulation and outputs; compare Y, dX and dW to original and reconstructed operands without calling this the full published NVFP4 recipe.

### [ ] Transpose consistency {#fp4-transpose}
Depends: #layout-ir-abi #precision-nvfp4 #fp4-precision-ledger
Refs: 500, 501

Implement training quantization with explicit row/column layouts and test 2D weight blocks so forward and backward use a coherent quantized weight representation.

- Case: A 16x16 weight block quantized with one shared block scale has a defined transpose representation; compare direct transpose with independently requantized layouts.
- Failure: Avoid double-quantization and wrong scale-axis reuse; test ragged blocks and zeros.

### [ ] Stochastic rounding {#fp4-stochastic}
Depends: #random-stream #precision-nvfp4 #fp4-precision-ledger
Refs: 500, 501

Implement reproducible random-stream ownership and statistically checked stochastic rounding for gradient quantization before using it in training.

- Case: Values between adjacent representable levels should round only to those neighbors with the declared probabilities over a bounded sample.
- Failure: Test exact zeros, saturation, separate row/column RNG use and architecture capability; a CUDA generation label does not prove stochastic-rounding instructions exist.

### [ ] Outlier transforms {#fp4-hadamard}
Depends: #la-basic-gemm #fp4-precision-ledger
Refs: 500, 501

Implement an orthogonal Hadamard transform with explicitly matched operand transforms and measure whether its quantization error benefit exceeds preparation overhead.

- Case: Verify (A H)(H^T B)=AB in the high-precision fixture before quantization, then compare gradient-update error and time.
- Failure: Do not transform only one GEMM operand or assume the same benefit for forward, dX and dW; RHT is an ablation, not magic error removal.

### [ ] Precision islands {#fp4-sensitive-stages .research}
Depends: #research-admission #optim-resume #training-mnist #fp4-training-baseline #fp4-recipe-parity
Refs: 501, 494

Lower one training stage at a time from a qualified mixed-precision baseline and identify which states or layers require higher precision to preserve the chosen learning target.

- Case: Ablate moments, master parameters, gradient accumulation, normalization and final layers separately with fixed data and report failures.
- Failure: Stopping thresholds must be set before the run; a single seed or tiny toy problem cannot establish billion-parameter stability.

After single-stage ablations, combine admitted precision choices in a complete training step and remeasure quality; individually acceptable changes are not assumed jointly safe.

### [ ] Low precision Muon {#fp4-muon}
Depends: #muon-newton-schulz #muon-polar-reference #fp4-training-baseline
Refs: 495, 501, 231

Compare low-precision products inside the Muon or polar update while keeping normalization, convergence checks and update-state precision independently controlled.

- Case: Compare identical momentum matrices using BF16, FP8 and admitted FP4 product policies, tracking singular-value distortion, update angle, training loss and total cost.
- Failure: Rounding can erase a small singular direction or turn a rank-deficient case into an unstable update; exact-SVD quality is not guaranteed by a fast GEMM.

Start with bounded product/error experiments; optional factorization alternatives and training-quality campaigns require their own later receipts.

### [ ] Training performance {#training-performance-ledger}
Depends: #profile-provider-admission #bench-qualified-envelope #fp4-precision-ledger
Refs: 502, 470, 501

Report mode-specific peak throughput, sustained microbenchmark throughput, algorithm FLOPs and end-to-end training time as separate quantities with explicit sparsity and FMA counting conventions.

- Case: Record dense FP4 and dense FP8 denominators separately; count FMA as two FLOPs and report optimizer, conversion and communication time in addition to model math.
- Failure: Do not divide BF16 work by an FP4 peak and interpret the ratio as idle physical Tensor Cores; do not mix sparse peak with dense executed work.
