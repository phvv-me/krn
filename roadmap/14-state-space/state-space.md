## [ ] State space kernels {#state-space}
Gate: Planned under krn.nn; the exact submodule spelling is an API proposal, and Mamba variants are parallel branches after shared primitives rather than mandatory sequential ports.

### [ ] Linear attention {#attention-linear-study .research}
Depends: #serve-version-seal
Refs: 336

Study recurrent and linear attention as separate mathematical operators with independent state and scan contracts rather than silently substituting them for softmax attention.

- Record the recurrence, state size, normalization and parallel scan needs before proposing a kernel API.

Treat this as a distinct mathematical/state-space operator with its own approximation and quality contract, not as an equivalent cached softmax-attention implementation.

### [ ] Source contract {#ssm-source-contract .research}
Depends: #serve-version-seal
Refs: 435, 436, 437, 438, 439, 440

Pin each Mamba paper and implementation revision with its license, tensor shapes, supported modes, state fields and numerical convention before translating its forward or backward kernel.

### [ ] Shared building blocks {#ssm-foundations}

#### [ ] State schema {#ssm-state-schema}
Depends: #return-structure #ssm-source-contract
Refs: 436, 438, 440

Define versioned state descriptors by variant, model configuration, sequence identity, dtype and device, including Mamba 3 recurrent state, rotary phase and previous projected inputs.

#### [ ] Causal convolution {#ssm-causal-conv}
Depends: #serve-linear-layers #ssm-source-contract
Refs: 435, 437, 441

Implement the Mamba 1 and 2 causal depthwise short convolution with explicit zero history, kernel orientation, ragged lengths and decode history without imposing that convolution on Mamba 3.

#### [ ] State ownership {#ssm-state-ownership}
Depends: #async-drain-ownership #ssm-state-schema
Refs: 436, 440

Provide fresh returned state by default and explicit in-place state updates with lifetime and failure semantics inherited from krn, rejecting concurrent writes and retaining storage until completion.

#### [ ] Sequence routing {#ssm-state-routing}
Depends: #scan-segmented #ssm-state-ownership
Refs: 440, 438

Implement explicit reset, gather and reorder operations for recurrent state so packed batches and request-slot reuse cannot mix sequences or stale state.

### [ ] Mamba 1 {#ssm-mamba1}

#### [ ] Selective recurrence {#ssm-mamba1-reference}
Depends: #math-surface #scan-serial-oracle #ssm-source-contract
Refs: 435, 436

Translate the selective-scan reference with explicit delta preprocessing, fixed or token-varying B and C, skip D and optional gate z, admitting the real path first and qualifying complex modes separately.

#### [ ] Selective prefill {#ssm-mamba1-prefill}
Depends: #scan-qualification #ssm-mamba1-reference
Refs: 435, 436

Implement selective prefill through the generic scan and compare both outputs and final state against the independent recurrence before adding fusion.

#### [ ] Selective decode {#ssm-mamba1-step}
Depends: #ssm-state-routing #ssm-mamba1-reference
Refs: 436

Implement a single-token selective update and compare token-by-token execution with prefill using the same coefficients, initial state and admitted rounding contract.

#### [ ] Mamba block {#ssm-mamba1-block}
Depends: #serve-linear-layers #ssm-causal-conv #ssm-mamba1-prefill #ssm-mamba1-step
Refs: 435, 436

Compose projections, causal convolution, selective scan, skip and gate into a Mamba 1 block whose result matches its pinned unfused reference before measuring fused schedules.

### [ ] Mamba 2 {#ssm-mamba2}

#### [ ] SSD reference {#ssm-mamba2-reference}
Depends: #scan-serial-oracle #la-basic-gemm #ssm-source-contract
Refs: 437, 438

Translate the four SSD stages of intra-chunk output, chunk state, inter-chunk recurrence and state-to-output projection with stable segment sums and a declared initial state.

#### [ ] Chunked SSD {#ssm-mamba2-prefill}
Depends: #scan-qualification #ssm-mamba2-reference
Refs: 437, 438

Implement SSD prefill with identity transitions for padded lanes and explicit ragged/reset boundaries instead of inheriting the reference restriction that length must divide chunk size.

#### [ ] SSD decode {#ssm-mamba2-step}
Depends: #ssm-state-routing #ssm-mamba2-reference
Refs: 437, 438

Implement recurrent SSD decode with head and group mapping, final-state export and prefill-to-decode handoff checked against the pinned Mamba 2 recurrence.

#### [ ] SSD block {#ssm-mamba2-block}
Depends: #serve-normalization #ssm-causal-conv #ssm-mamba2-prefill #ssm-mamba2-step
Refs: 437, 438

Compose Mamba 2 normalization, gating, projections and causal convolution around SSD while measuring matrix-update efficiency separately from whole-block speed.

### [ ] Mamba 3 {#ssm-mamba3}

#### [ ] Mamba 3 oracle {#ssm-mamba3-reference}
Depends: #complex-arithmetic #ssm-source-contract #ssm-state-schema
Refs: 439, 440, 441

Derive a scalar exponential-trapezoidal reference from the paper and cross-check interpolation, previous-input terms, phase updates and boundary initialization against the pinned source before optimizing.

#### [ ] State rotations {#ssm-mamba3-rotary}
Depends: #serve-rotary-embedding #ssm-mamba3-reference
Refs: 439, 440

Implement the admitted real-pair representation of complex state rotations with explicit pairing and angle carry, testing chunk boundaries and SISO versus MIMO source conventions.

#### [ ] SISO execution {#ssm-mamba3-siso}
Depends: #serve-normalization #ssm-state-routing #ssm-mamba3-rotary
Refs: 439, 440

Implement SISO prefill and decode as separately qualified schedules with B/C normalization and all carried state checked against the Mamba 3 oracle.

#### [ ] MIMO execution {#ssm-mamba3-mimo}
Depends: #la-basic-gemm #serve-normalization #ssm-state-routing #ssm-mamba3-reference #ssm-mamba3-rotary
Refs: 439, 440

Implement rank-aware MIMO projections and state updates after validating their shapes and normalization, refusing unsupported ranks or layouts instead of silently running SISO.

### [ ] State space evidence {#ssm-evidence}

#### [ ] Chunk parity {#ssm-chunk-parity .verify}
Depends: #ssm-mamba1-parity #ssm-mamba2-parity #ssm-mamba3-siso-parity #ssm-mamba3-mimo-parity
Refs: 436, 438, 440

Check full prefill, arbitrary chunking and repeated decode on zero-length, ragged and reset sequences, comparing outputs and every carried field with tolerance unless stronger invariance was explicitly admitted. This retained task is the family summary; each variant has an independent receipt and may be documented or released before this summary closes.

#### [ ] Long recurrence {#ssm-numerical-drift .verify}
Depends: #repro-inputs #repro-interpretation #ssm-chunk-parity
Refs: 435, 437, 439

Measure long-sequence decay, growth, cancellation, state-storage rounding and reset leakage across precisions, refusing unsupported accuracy claims instead of assuming a small local error stays small.

#### [ ] State gradients {#ssm-gradient-contract .research}
Depends: #nn-training-scope #ssm-source-contract
Refs: 436, 440, 446

Specify whether initial state, final state and carried auxiliary fields participate in gradients before implementing backward, preserving any intentional difference from upstream final-state gradient limitations.

#### [ ] Recurrence backward {#ssm-backward}
Depends: #ssm-mamba1-gradients #ssm-mamba2-gradients #ssm-mamba3-siso-gradients #ssm-mamba3-mimo-gradients
Refs: 436, 440

Implement explicitly admitted VJPs with checkpoint or recompute budgets and boundary-state gradients, comparing tiny finite differences and trusted autodiff without claiming inference receipts prove training support. This retained task is the family summary; each variant has an independent receipt and may be documented or released before this summary closes.

#### [ ] Backend comparisons {#ssm-backend-bench .verify}
Depends: #ssm-mamba1-measurements #ssm-mamba2-measurements #ssm-mamba3-siso-measurements #ssm-mamba3-mimo-measurements
Refs: 435, 437, 439, 440

Benchmark prefill, decode and handoff separately with pinned shapes, state sizes, precision, source revisions and compilation costs, validating every tuning candidate before promotion on each target.

- Use private copies of initial state for each tuning candidate and reset timed trials consistently, distinguishing one-step latency from a real multi-step decode sequence.
- Include state schema, variant, rank and precision in the cache signature while keeping runtime state values out of ordinary specialization keys.

This retained task is the family summary; each variant has an independent receipt and may be documented or released before this summary closes.

#### [ ] State space guide {#ssm-guide .verify}
Depends: #ssm-mamba1-measurements #ssm-mamba2-measurements #ssm-mamba3-siso-measurements #ssm-mamba3-mimo-measurements
Refs: 436, 438, 440

Publish the scalar recurrence, three version-specific translations and chunk/decode examples with readable outputs and links to capability receipts rather than presenting planned code as implemented support. This retained task is the family summary; each variant has an independent receipt and may be documented or released before this summary closes.

### [ ] Mamba1 {#ssm-mamba1-acceptance}
Refs: 435, 436

Independent variant acceptance.

#### [ ] Sequence parity {#ssm-mamba1-parity .verify}
Depends: #repro-inputs #repro-interpretation #ssm-mamba1-block
Refs: 435, 436

Qualify mamba1 full sequence, supported chunk sizes and step execution against its own pinned reference, including ragged tails, resets, state ownership and numerical drift; other Mamba variants do not gate this receipt.

#### [ ] Gradient evidence {#ssm-mamba1-gradients .verify}
Depends: #nn-vjp-checks #ssm-gradient-contract #ssm-mamba1-parity
Refs: 435, 436

Qualify only the declared mamba1 backward modes against an independent derivative reference, recording saved-state and mutation limits and rejecting unsupported gradient requests.

#### [ ] Scoped measurements {#ssm-mamba1-measurements .verify}
Depends: #bench-workload #tune-correctness #ssm-mamba1-parity
Refs: 435, 436

Publish mamba1 source, expected output and admitted target/precision timings after its own correctness evidence, without waiting for another variant.

### [ ] Mamba2 {#ssm-mamba2-acceptance}
Refs: 437, 438

Independent variant acceptance.

#### [ ] Sequence parity {#ssm-mamba2-parity .verify}
Depends: #repro-inputs #repro-interpretation #ssm-mamba2-block
Refs: 437, 438

Qualify mamba2 full sequence, supported chunk sizes and step execution against its own pinned reference, including ragged tails, resets, state ownership and numerical drift; other Mamba variants do not gate this receipt.

#### [ ] Gradient evidence {#ssm-mamba2-gradients .verify}
Depends: #nn-vjp-checks #ssm-gradient-contract #ssm-mamba2-parity
Refs: 437, 438

Qualify only the declared mamba2 backward modes against an independent derivative reference, recording saved-state and mutation limits and rejecting unsupported gradient requests.

#### [ ] Scoped measurements {#ssm-mamba2-measurements .verify}
Depends: #bench-workload #tune-correctness #ssm-mamba2-parity
Refs: 437, 438

Publish mamba2 source, expected output and admitted target/precision timings after its own correctness evidence, without waiting for another variant.

### [ ] Mamba3 Siso {#ssm-mamba3-siso-acceptance}
Refs: 439, 440, 441

Independent variant acceptance.

#### [ ] Sequence parity {#ssm-mamba3-siso-parity .verify}
Depends: #repro-inputs #repro-interpretation #ssm-mamba3-siso
Refs: 439, 440, 441

Qualify mamba3-siso full sequence, supported chunk sizes and step execution against its own pinned reference, including ragged tails, resets, state ownership and numerical drift; other Mamba variants do not gate this receipt.

#### [ ] Gradient evidence {#ssm-mamba3-siso-gradients .verify}
Depends: #nn-vjp-checks #ssm-gradient-contract #ssm-mamba3-siso-parity
Refs: 439, 440, 441

Qualify only the declared mamba3-siso backward modes against an independent derivative reference, recording saved-state and mutation limits and rejecting unsupported gradient requests.

#### [ ] Scoped measurements {#ssm-mamba3-siso-measurements .verify}
Depends: #bench-workload #tune-correctness #ssm-mamba3-siso-parity
Refs: 439, 440, 441

Publish mamba3-siso source, expected output and admitted target/precision timings after its own correctness evidence, without waiting for another variant.

### [ ] Mamba3 Mimo {#ssm-mamba3-mimo-acceptance}
Refs: 439, 440, 441

Independent variant acceptance.

#### [ ] Sequence parity {#ssm-mamba3-mimo-parity .verify}
Depends: #repro-inputs #repro-interpretation #ssm-mamba3-mimo
Refs: 439, 440, 441

Qualify mamba3-mimo full sequence, supported chunk sizes and step execution against its own pinned reference, including ragged tails, resets, state ownership and numerical drift; other Mamba variants do not gate this receipt.

#### [ ] Gradient evidence {#ssm-mamba3-mimo-gradients .verify}
Depends: #nn-vjp-checks #ssm-gradient-contract #ssm-mamba3-mimo-parity
Refs: 439, 440, 441

Qualify only the declared mamba3-mimo backward modes against an independent derivative reference, recording saved-state and mutation limits and rejecting unsupported gradient requests.

#### [ ] Scoped measurements {#ssm-mamba3-mimo-measurements .verify}
Depends: #bench-workload #tune-correctness #ssm-mamba3-mimo-parity
Refs: 439, 440, 441

Publish mamba3-mimo source, expected output and admitted target/precision timings after its own correctness evidence, without waiting for another variant.
