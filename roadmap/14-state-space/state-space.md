## [ ] State space kernels {#state-space}
Gate: Planned under krn.nn; the exact submodule spelling is an API proposal, and Mamba variants are parallel branches after shared primitives rather than mandatory sequential ports.

### [ ] Linear attention {#attention-linear-study .research}
Depends: #serve-version-seal

### [ ] Source contract {#ssm-source-contract .research}
Depends: #serve-version-seal

### [ ] Shared building blocks {#ssm-foundations}

#### [ ] State schema {#ssm-state-schema}
Depends: #return-structure #ssm-source-contract

#### [ ] Causal convolution {#ssm-causal-conv}
Depends: #serve-linear-layers #ssm-source-contract

#### [ ] State ownership {#ssm-state-ownership}
Depends: #async-drain-ownership #ssm-state-schema

#### [ ] Sequence routing {#ssm-state-routing}
Depends: #scan-segmented #ssm-state-ownership

### [ ] Mamba 1 {#ssm-mamba1}

#### [ ] Selective recurrence {#ssm-mamba1-reference}
Depends: #math-surface #scan-serial-oracle #ssm-source-contract

#### [ ] Selective prefill {#ssm-mamba1-prefill}
Depends: #scan-qualification #ssm-mamba1-reference

#### [ ] Selective decode {#ssm-mamba1-step}
Depends: #ssm-state-routing #ssm-mamba1-reference

#### [ ] Mamba block {#ssm-mamba1-block}
Depends: #serve-linear-layers #ssm-causal-conv #ssm-mamba1-prefill #ssm-mamba1-step

### [ ] Mamba 2 {#ssm-mamba2}

#### [ ] SSD reference {#ssm-mamba2-reference}
Depends: #scan-serial-oracle #la-basic-gemm #ssm-source-contract

#### [ ] Chunked SSD {#ssm-mamba2-prefill}
Depends: #scan-qualification #ssm-mamba2-reference

#### [ ] SSD decode {#ssm-mamba2-step}
Depends: #ssm-state-routing #ssm-mamba2-reference

#### [ ] SSD block {#ssm-mamba2-block}
Depends: #serve-normalization #ssm-causal-conv #ssm-mamba2-prefill #ssm-mamba2-step

### [ ] Mamba 3 {#ssm-mamba3}

#### [ ] Mamba 3 oracle {#ssm-mamba3-reference}
Depends: #complex-arithmetic #ssm-source-contract #ssm-state-schema

#### [ ] State rotations {#ssm-mamba3-rotary}
Depends: #serve-rotary-embedding #ssm-mamba3-reference

#### [ ] SISO execution {#ssm-mamba3-siso}
Depends: #serve-normalization #ssm-state-routing #ssm-mamba3-rotary

#### [ ] MIMO execution {#ssm-mamba3-mimo}
Depends: #la-basic-gemm #serve-normalization #ssm-state-routing #ssm-mamba3-reference #ssm-mamba3-rotary

### [ ] State space evidence {#ssm-evidence}

#### [ ] Chunk parity {#ssm-chunk-parity .verify}
Depends: #ssm-mamba1-parity #ssm-mamba2-parity #ssm-mamba3-siso-parity #ssm-mamba3-mimo-parity

#### [ ] Long recurrence {#ssm-numerical-drift .verify}
Depends: #repro-inputs #repro-interpretation #ssm-chunk-parity

#### [ ] State gradients {#ssm-gradient-contract .research}
Depends: #nn-training-scope #ssm-source-contract

#### [ ] Recurrence backward {#ssm-backward}
Depends: #ssm-mamba1-gradients #ssm-mamba2-gradients #ssm-mamba3-siso-gradients #ssm-mamba3-mimo-gradients

#### [ ] Backend comparisons {#ssm-backend-bench .verify}
Depends: #ssm-mamba1-measurements #ssm-mamba2-measurements #ssm-mamba3-siso-measurements #ssm-mamba3-mimo-measurements

#### [ ] State space guide {#ssm-guide .verify}
Depends: #ssm-mamba1-measurements #ssm-mamba2-measurements #ssm-mamba3-siso-measurements #ssm-mamba3-mimo-measurements

### [ ] Mamba1 {#ssm-mamba1-acceptance}

#### [ ] Sequence parity {#ssm-mamba1-parity .verify}
Depends: #repro-inputs #repro-interpretation #ssm-mamba1-block

#### [ ] Gradient evidence {#ssm-mamba1-gradients .verify}
Depends: #nn-vjp-checks #ssm-gradient-contract #ssm-mamba1-parity

#### [ ] Scoped measurements {#ssm-mamba1-measurements .verify}
Depends: #bench-workload #tune-correctness #ssm-mamba1-parity

### [ ] Mamba2 {#ssm-mamba2-acceptance}

#### [ ] Sequence parity {#ssm-mamba2-parity .verify}
Depends: #repro-inputs #repro-interpretation #ssm-mamba2-block

#### [ ] Gradient evidence {#ssm-mamba2-gradients .verify}
Depends: #nn-vjp-checks #ssm-gradient-contract #ssm-mamba2-parity

#### [ ] Scoped measurements {#ssm-mamba2-measurements .verify}
Depends: #bench-workload #tune-correctness #ssm-mamba2-parity

### [ ] Mamba3 Siso {#ssm-mamba3-siso-acceptance}

#### [ ] Sequence parity {#ssm-mamba3-siso-parity .verify}
Depends: #repro-inputs #repro-interpretation #ssm-mamba3-siso

#### [ ] Gradient evidence {#ssm-mamba3-siso-gradients .verify}
Depends: #nn-vjp-checks #ssm-gradient-contract #ssm-mamba3-siso-parity

#### [ ] Scoped measurements {#ssm-mamba3-siso-measurements .verify}
Depends: #bench-workload #tune-correctness #ssm-mamba3-siso-parity

### [ ] Mamba3 Mimo {#ssm-mamba3-mimo-acceptance}

#### [ ] Sequence parity {#ssm-mamba3-mimo-parity .verify}
Depends: #repro-inputs #repro-interpretation #ssm-mamba3-mimo

#### [ ] Gradient evidence {#ssm-mamba3-mimo-gradients .verify}
Depends: #nn-vjp-checks #ssm-gradient-contract #ssm-mamba3-mimo-parity

#### [ ] Scoped measurements {#ssm-mamba3-mimo-measurements .verify}
Depends: #bench-workload #tune-correctness #ssm-mamba3-mimo-parity
