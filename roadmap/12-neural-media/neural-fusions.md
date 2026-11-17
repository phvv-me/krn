## [~] krn.nn layers {#neural-fusions}
Gate: Reuse existing normalization, rotary, linear, attention and MoE tasks; add bounded compositions under krn.nn without a model framework or a mandatory PyTorch dependency.

### [ ] Layer inventory {#nn-source-contract .research}
Depends: #serve-version-seal
Refs: 444, 446, 442, 443

Pin a per-operator Liger and Hugging Face reference with forward and backward signatures, dtype, shape, device and reduction support rather than inheriting repository-wide compatibility claims.

### [ ] Activation variants {#nn-activation-variants}
Depends: #math-oracles #callable-effects #serve-linear-layers #nn-source-contract
Refs: 444, 447

Define exact and approximate GELU, SiLU, SwiGLU and GeGLU as separate callable contracts with gated split dimensions, bias order, output dtype and extreme-input cases.

### [ ] Residual normalization {#nn-residual-norm}
Depends: #return-structure #serve-normalization #nn-source-contract
Refs: 444, 447

Fuse residual addition with RMSNorm or LayerNorm only after fixing cast order, epsilon location, variance convention and whether the residual is also returned.

### [ ] GEMM epilogues {#nn-gemm-epilogue}
Depends: #callable-cases #la-basic-gemm #nn-activation-variants
Refs: 444, 442

Compose GEMM with bias and a typed activation callback while retaining the declared accumulator and cast boundaries, measuring saved launches and traffic against the same unfused semantics.

### [ ] Embedding gather {#nn-embedding-gather}
Depends: #return-allocation #nn-source-contract
Refs: 444, 447

Implement embedding gather with explicit index bounds and padding semantics, distinguishing duplicate reads from the repeated-index reductions required by its backward.

### [ ] Loss kernels {#nn-losses}

#### [ ] Loss edge cases {#nn-loss-policy .contract}
Depends: #num-softmax-nonfinite #nn-source-contract
Refs: 445, 448

Fail fast on invalid cross-entropy targets, admitted nonfinite arithmetic or undefined mean normalization, with sum over zero admitted terms equal to zero and zero-denominator mean raising ZeroDivisionError.

- Validate ignore-index and class-weight rules per operation; explicit IEEE alternatives do not silently become defaults.

#### [ ] Cross entropy {#nn-cross-entropy}
Depends: #reduce-native #nn-loss-policy
Refs: 444, 445, 448

Implement stable cross entropy with explicit class axis, target form, reduction, ignore index, class weights and label smoothing, starting from a finite unweighted oracle before enabling admitted variants.

#### [ ] Linear cross entropy {#nn-linear-cross-entropy}
Depends: #tune-correctness #la-basic-gemm #nn-cross-entropy
Refs: 445, 446, 448

Fuse linear projection and cross entropy using bounded vocabulary or token chunks so the full token-by-vocabulary logits matrix is not required, comparing loss and peak workspace with the identical unfused operation.

#### [ ] Fused loss gradients {#nn-loss-gradients}
Depends: #nn-linear-cross-entropy #nn-vjp-checks
Refs: 445, 446

Compute admitted input, weight and bias VJPs with explicit saved-state or recompute cost, including reduction scaling and an arbitrary incoming gradient rather than assuming backward starts from one.

### [~] Training boundary {#nn-training}

#### [x] Training scope {#nn-training-scope .contract}
Depends: #nn-source-contract
Refs: 444, 446, 436

Accepted: qualify forward kernels first and integrate selected backward rules into PyTorch autograd through optional adapters rather than building a krn autograd engine.

#### [ ] Gradient checks {#nn-vjp-checks}
Depends: #return-structure #async-drain-ownership #nn-training-scope
Refs: 446, 445, 454, 455

Check operator registration with torch.library.opcheck and gradient mathematics separately with gradcheck or independent directional references, including non-unit incoming gradients, saved-tensor mutation, autocast, dtype and stream behavior.

#### [ ] Framework adapters {#nn-framework-adapters}
Depends: #framework-memory #nn-vjp-checks
Refs: 444, 443, 454, 455

Expose selected krn.nn kernels through optional torch.library custom operators with accurate mutation schemas, fake/meta implementations, registered autograd formulas and stream ownership, using torch.autograd.Function only for an independently justified integration case.

### [ ] Optional extensions {#nn-extensions}

#### [ ] Spatial layers {#nn-conv-pooling .research}
Depends: #nn-source-contract
Refs: 444, 435, 447

Select a bounded convolution or pooling example only when it tests a missing layout, stencil or reduction capability, defining padding, dilation, groups and tie behavior before proposing broad torch.nn parity.

#### [ ] Post-training losses {#nn-posttraining-losses .research}
Depends: #nn-loss-gradients
Refs: 444, 446

Compare KL, JSD and one DPO or GRPO fused-loss use case for reusable primitives and measured workload value before scheduling the full catalogue of model-specific losses.

#### [ ] Hub integration {#nn-hub-boundary .research}
Depends: #release-cpu #release-gpu #nn-source-contract
Refs: 442, 443

Study HF kernel metadata, revision pinning and per-build compatibility for optional baselines and adapters while retaining krn source/JIT distribution and avoiding a required download of precompiled krn kernels. Keep the optional Torch adapter outside core imports and do not advertise second derivatives, vmap or export until separately registered and checked.

### [ ] Fusion evidence {#nn-fusion-evidence .verify}
Depends: #bench-workload #nn-residual-norm #nn-gemm-epilogue #nn-linear-cross-entropy
Refs: 446, 445, 443

Compare each fused kernel with its unfused counterpart for output, gradients when claimed, peak live memory, launches, cold compilation and warm latency on the same shape, dtype and target.

### [ ] Layer guide {#nn-guide .verify}
Depends: #nn-fusion-evidence
Refs: 444, 445, 443

Publish unfused-to-fused layer examples with tiny expected values, explicit unsupported modes and separate forward and training receipts.

### [ ] Layer normalization {#lesson-4-focused-4}
Depends: #num-zero #acc-family-contract #perf-reductions
Refs: 263

Publish one focused lesson.

- Input: x=\[1,3], weight=\[1,1], bias=\[0,0], epsilon=0.
- Expected: Output=\[-1,1] under population variance; a constant row with positive epsilon returns zeros. This is separate from RMS normalization.
- Failure: An empty reduction follows the accepted empty-mean error contract.

### [ ] Pinned source map {#serve-version-seal .research}
Refs: 311, 280, 345, 347, 349, 306

Before implementation refresh task-specific papers and source links, pin the upstream commit and per-file license in the lake, and record the exact shape, architecture and precision contract instead of treating a repository name as a benchmark.
