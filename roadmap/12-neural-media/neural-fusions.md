## [~] krn.nn layers {#neural-fusions}
Gate: Reuse existing normalization, rotary, linear, attention and MoE tasks; add bounded compositions under krn.nn without a model framework or a mandatory PyTorch dependency.

### [ ] Layer inventory {#nn-source-contract .research}
Depends: #serve-version-seal

### [ ] Activation variants {#nn-activation-variants}
Depends: #math-oracles #callable-effects #serve-linear-layers #nn-source-contract

### [ ] Residual normalization {#nn-residual-norm}
Depends: #return-structure #serve-normalization #nn-source-contract

### [ ] GEMM epilogues {#nn-gemm-epilogue}
Depends: #callable-cases #la-basic-gemm #nn-activation-variants

### [ ] Embedding gather {#nn-embedding-gather}
Depends: #return-allocation #nn-source-contract

### [ ] Loss kernels {#nn-losses}

#### [ ] Loss edge cases {#nn-loss-policy .contract}
Depends: #num-softmax-nonfinite #nn-source-contract

#### [ ] Cross entropy {#nn-cross-entropy}
Depends: #reduce-native #nn-loss-policy

#### [ ] Linear cross entropy {#nn-linear-cross-entropy}
Depends: #tune-correctness #la-basic-gemm #nn-cross-entropy

#### [ ] Fused loss gradients {#nn-loss-gradients}
Depends: #nn-linear-cross-entropy #nn-vjp-checks

### [~] Training boundary {#nn-training}

#### [x] Training scope {#nn-training-scope .contract}
Depends: #nn-source-contract

#### [ ] Gradient checks {#nn-vjp-checks}
Depends: #return-structure #async-drain-ownership #nn-training-scope

#### [ ] Framework adapters {#nn-framework-adapters}
Depends: #framework-memory #nn-vjp-checks

### [ ] Optional extensions {#nn-extensions}

#### [ ] Spatial layers {#nn-conv-pooling .research}
Depends: #nn-source-contract

#### [ ] Post-training losses {#nn-posttraining-losses .research}
Depends: #nn-loss-gradients

#### [ ] Hub integration {#nn-hub-boundary .research}
Depends: #release-cpu #release-gpu #nn-source-contract

### [ ] Fusion evidence {#nn-fusion-evidence .verify}
Depends: #bench-workload #nn-residual-norm #nn-gemm-epilogue #nn-linear-cross-entropy

### [ ] Layer guide {#nn-guide .verify}
Depends: #nn-fusion-evidence

### [ ] Layer normalization {#lesson-4-focused-4}
Depends: #num-zero #acc-family-contract #perf-reductions

### [ ] Pinned source map {#serve-version-seal .research}
