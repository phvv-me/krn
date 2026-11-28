## [~] krn.nn layers {#neural-fusions}
Gate: Reuse existing normalization, rotary, linear, attention and MoE tasks; add bounded compositions under krn.nn without a model framework or a mandatory PyTorch dependency.

### [ ] Layer inventory {#nn-source-contract .research}
Depends: #serve-version-seal
Refs: 444, 446, 442, 443

### [ ] Activation variants {#nn-activation-variants}
Depends: #math-oracles #callable-effects #serve-linear-layers #nn-source-contract
Refs: 444, 447

### [ ] Residual normalization {#nn-residual-norm}
Depends: #return-structure #serve-normalization #nn-source-contract
Refs: 444, 447

### [ ] GEMM epilogues {#nn-gemm-epilogue}
Depends: #callable-cases #la-basic-gemm #nn-activation-variants
Refs: 444, 442

### [ ] Embedding gather {#nn-embedding-gather}
Depends: #return-allocation #nn-source-contract
Refs: 444, 447

### [ ] Loss kernels {#nn-losses}

#### [ ] Loss edge cases {#nn-loss-policy .contract}
Depends: #num-softmax-nonfinite #nn-source-contract
Refs: 445, 448

#### [ ] Cross entropy {#nn-cross-entropy}
Depends: #reduce-native #nn-loss-policy
Refs: 444, 445, 448

#### [ ] Linear cross entropy {#nn-linear-cross-entropy}
Depends: #tune-correctness #la-basic-gemm #nn-cross-entropy
Refs: 445, 446, 448

#### [ ] Fused loss gradients {#nn-loss-gradients}
Depends: #nn-linear-cross-entropy #nn-vjp-checks
Refs: 445, 446

### [~] Training boundary {#nn-training}

#### [x] Training scope {#nn-training-scope .contract}
Depends: #nn-source-contract
Refs: 444, 446, 436

#### [ ] Gradient checks {#nn-vjp-checks}
Depends: #return-structure #async-drain-ownership #nn-training-scope
Refs: 446, 445, 454, 455

#### [ ] Framework adapters {#nn-framework-adapters}
Depends: #framework-memory #nn-vjp-checks
Refs: 444, 443, 454, 455

### [ ] Optional extensions {#nn-extensions}

#### [ ] Spatial layers {#nn-conv-pooling .research}
Depends: #nn-source-contract
Refs: 444, 435, 447

#### [ ] Post-training losses {#nn-posttraining-losses .research}
Depends: #nn-loss-gradients
Refs: 444, 446

#### [ ] Hub integration {#nn-hub-boundary .research}
Depends: #release-cpu #release-gpu #nn-source-contract
Refs: 442, 443

### [ ] Fusion evidence {#nn-fusion-evidence .verify}
Depends: #bench-workload #nn-residual-norm #nn-gemm-epilogue #nn-linear-cross-entropy
Refs: 446, 445, 443

### [ ] Layer guide {#nn-guide .verify}
Depends: #nn-fusion-evidence
Refs: 444, 445, 443

### [ ] Layer normalization {#lesson-4-focused-4}
Depends: #num-zero #acc-family-contract #perf-reductions
Refs: 263

### [ ] Pinned source map {#serve-version-seal .research}
Refs: 311, 280, 345, 347, 349, 306
