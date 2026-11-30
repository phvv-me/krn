## [ ] Kernel qualification {#serving}
Gate: Measure admitted kernels independently of downstream engine selection.

### [ ] Attention evidence {#attention-evidence}

Use workload-matched baselines and keep raw measurements in the Mainboard lake.

#### [ ] Case matrix {#attention-validation-grid}
Depends: #attention-head-contract #attention-jagged-contract #attention-state-contract

#### [ ] Independent oracle {#attention-reference-cases .verify}
Depends: #attention-validation-grid

#### [ ] Language comparison {#attention-language-pairs}
Depends: #bench-semantic-admission #bench-source-size #attention-reference-cases

#### [ ] Full cost {#attention-timing}
Depends: #bench-build-clean #bench-throughput #bench-memory-regimes #attention-language-pairs

#### [ ] Attention guides {#attention-doc-cases}
Depends: #attention-reference-cases
