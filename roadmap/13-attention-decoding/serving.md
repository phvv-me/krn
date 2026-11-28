## [ ] Kernel qualification {#serving}
Gate: Measure admitted kernels independently of downstream engine selection.

### [ ] Attention evidence {#attention-evidence}

Use workload-matched baselines and keep raw measurements in the Mainboard lake.

#### [ ] Case matrix {#attention-validation-grid}
Depends: #attention-head-contract #attention-jagged-contract #attention-state-contract
Refs: 314, 280, 343, 344

#### [ ] Independent oracle {#attention-reference-cases .verify}
Depends: #attention-validation-grid
Refs: 314, 343, 332

#### [ ] Language comparison {#attention-language-pairs}
Depends: #bench-semantic-admission #bench-source-size #attention-reference-cases
Refs: 343, 344, 323, 345, 347, 349, 355, 356, 358

#### [ ] Full cost {#attention-timing}
Depends: #bench-build-clean #bench-throughput #bench-memory-regimes #attention-language-pairs
Refs: 325, 322, 280

#### [ ] Attention guides {#attention-doc-cases}
Depends: #attention-reference-cases
Refs: 343, 344, 281
