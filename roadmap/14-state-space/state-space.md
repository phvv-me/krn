## [ ] State space kernels {#state-space}
Gate: Planned under krn.nn; the exact submodule spelling is an API proposal, and Mamba variants are parallel branches after shared primitives rather than mandatory sequential ports.

### [ ] Linear attention {#attention-linear-study .research}
Depends: #serve-version-seal
Refs: 336

### [ ] Source contract {#ssm-source-contract .research}
Depends: #serve-version-seal
Refs: 435, 436, 437, 438, 439, 440

### [ ] Shared building blocks {#ssm-foundations}

#### [ ] State schema {#ssm-state-schema}
Depends: #return-structure #ssm-source-contract
Refs: 436, 438, 440

#### [ ] Causal convolution {#ssm-causal-conv}
Depends: #serve-linear-layers #ssm-source-contract
Refs: 435, 437, 441

#### [ ] State ownership {#ssm-state-ownership}
Depends: #async-drain-ownership #ssm-state-schema
Refs: 436, 440

#### [ ] Sequence routing {#ssm-state-routing}
Depends: #scan-segmented #ssm-state-ownership
Refs: 440, 438

### [ ] Mamba 1 {#ssm-mamba1}

#### [ ] Selective recurrence {#ssm-mamba1-reference}
Depends: #math-surface #scan-serial-oracle #ssm-source-contract
Refs: 435, 436

#### [ ] Selective prefill {#ssm-mamba1-prefill}
Depends: #scan-qualification #ssm-mamba1-reference
Refs: 435, 436

#### [ ] Selective decode {#ssm-mamba1-step}
Depends: #ssm-state-routing #ssm-mamba1-reference
Refs: 436

#### [ ] Mamba block {#ssm-mamba1-block}
Depends: #serve-linear-layers #ssm-causal-conv #ssm-mamba1-prefill #ssm-mamba1-step
Refs: 435, 436

### [ ] Mamba 2 {#ssm-mamba2}

#### [ ] SSD reference {#ssm-mamba2-reference}
Depends: #scan-serial-oracle #la-basic-gemm #ssm-source-contract
Refs: 437, 438

#### [ ] Chunked SSD {#ssm-mamba2-prefill}
Depends: #scan-qualification #ssm-mamba2-reference
Refs: 437, 438

#### [ ] SSD decode {#ssm-mamba2-step}
Depends: #ssm-state-routing #ssm-mamba2-reference
Refs: 437, 438

#### [ ] SSD block {#ssm-mamba2-block}
Depends: #serve-normalization #ssm-causal-conv #ssm-mamba2-prefill #ssm-mamba2-step
Refs: 437, 438

### [ ] Mamba 3 {#ssm-mamba3}

#### [ ] Mamba 3 oracle {#ssm-mamba3-reference}
Depends: #complex-arithmetic #ssm-source-contract #ssm-state-schema
Refs: 439, 440, 441

#### [ ] State rotations {#ssm-mamba3-rotary}
Depends: #serve-rotary-embedding #ssm-mamba3-reference
Refs: 439, 440

#### [ ] SISO execution {#ssm-mamba3-siso}
Depends: #serve-normalization #ssm-state-routing #ssm-mamba3-rotary
Refs: 439, 440

#### [ ] MIMO execution {#ssm-mamba3-mimo}
Depends: #la-basic-gemm #serve-normalization #ssm-state-routing #ssm-mamba3-reference #ssm-mamba3-rotary
Refs: 439, 440

### [ ] State space evidence {#ssm-evidence}

#### [ ] Chunk parity {#ssm-chunk-parity .verify}
Depends: #ssm-mamba1-parity #ssm-mamba2-parity #ssm-mamba3-siso-parity #ssm-mamba3-mimo-parity
Refs: 436, 438, 440

#### [ ] Long recurrence {#ssm-numerical-drift .verify}
Depends: #repro-inputs #repro-interpretation #ssm-chunk-parity
Refs: 435, 437, 439

#### [ ] State gradients {#ssm-gradient-contract .research}
Depends: #nn-training-scope #ssm-source-contract
Refs: 436, 440, 446

#### [ ] Recurrence backward {#ssm-backward}
Depends: #ssm-mamba1-gradients #ssm-mamba2-gradients #ssm-mamba3-siso-gradients #ssm-mamba3-mimo-gradients
Refs: 436, 440

#### [ ] Backend comparisons {#ssm-backend-bench .verify}
Depends: #ssm-mamba1-measurements #ssm-mamba2-measurements #ssm-mamba3-siso-measurements #ssm-mamba3-mimo-measurements
Refs: 435, 437, 439, 440

#### [ ] State space guide {#ssm-guide .verify}
Depends: #ssm-mamba1-measurements #ssm-mamba2-measurements #ssm-mamba3-siso-measurements #ssm-mamba3-mimo-measurements
Refs: 436, 438, 440

### [ ] Mamba1 {#ssm-mamba1-acceptance}
Refs: 435, 436

#### [ ] Sequence parity {#ssm-mamba1-parity .verify}
Depends: #repro-inputs #repro-interpretation #ssm-mamba1-block
Refs: 435, 436

#### [ ] Gradient evidence {#ssm-mamba1-gradients .verify}
Depends: #nn-vjp-checks #ssm-gradient-contract #ssm-mamba1-parity
Refs: 435, 436

#### [ ] Scoped measurements {#ssm-mamba1-measurements .verify}
Depends: #bench-workload #tune-correctness #ssm-mamba1-parity
Refs: 435, 436

### [ ] Mamba2 {#ssm-mamba2-acceptance}
Refs: 437, 438

#### [ ] Sequence parity {#ssm-mamba2-parity .verify}
Depends: #repro-inputs #repro-interpretation #ssm-mamba2-block
Refs: 437, 438

#### [ ] Gradient evidence {#ssm-mamba2-gradients .verify}
Depends: #nn-vjp-checks #ssm-gradient-contract #ssm-mamba2-parity
Refs: 437, 438

#### [ ] Scoped measurements {#ssm-mamba2-measurements .verify}
Depends: #bench-workload #tune-correctness #ssm-mamba2-parity
Refs: 437, 438

### [ ] Mamba3 Siso {#ssm-mamba3-siso-acceptance}
Refs: 439, 440, 441

#### [ ] Sequence parity {#ssm-mamba3-siso-parity .verify}
Depends: #repro-inputs #repro-interpretation #ssm-mamba3-siso
Refs: 439, 440, 441

#### [ ] Gradient evidence {#ssm-mamba3-siso-gradients .verify}
Depends: #nn-vjp-checks #ssm-gradient-contract #ssm-mamba3-siso-parity
Refs: 439, 440, 441

#### [ ] Scoped measurements {#ssm-mamba3-siso-measurements .verify}
Depends: #bench-workload #tune-correctness #ssm-mamba3-siso-parity
Refs: 439, 440, 441

### [ ] Mamba3 Mimo {#ssm-mamba3-mimo-acceptance}
Refs: 439, 440, 441

#### [ ] Sequence parity {#ssm-mamba3-mimo-parity .verify}
Depends: #repro-inputs #repro-interpretation #ssm-mamba3-mimo
Refs: 439, 440, 441

#### [ ] Gradient evidence {#ssm-mamba3-mimo-gradients .verify}
Depends: #nn-vjp-checks #ssm-gradient-contract #ssm-mamba3-mimo-parity
Refs: 439, 440, 441

#### [ ] Scoped measurements {#ssm-mamba3-mimo-measurements .verify}
Depends: #bench-workload #tune-correctness #ssm-mamba3-mimo-parity
Refs: 439, 440, 441
