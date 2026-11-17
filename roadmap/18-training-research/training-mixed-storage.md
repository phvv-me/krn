## [ ] Heterogeneous storage {#training-mixed-storage}
Gate: An explicit experimental representation does not change default checked arithmetic.

### [ ] Storage semantics {#mixed-representation .research}
Depends: #quant-format #sparse-formats
Refs: 473, 474, 475, 476

Define separate block-typed, additive-correction and replacement-exception representations with explicit storage descriptors, logical dtype and absent-entry meaning instead of pretending an ordinary dense tensor has several dtypes.

### [ ] Typed blocks {#mixed-block-storage}
Depends: #mixed-representation
Refs: 473, 474, 475, 476

Group disjoint matrix tiles by storage precision with stable coordinates and scales, round-trip a 4 by 4 matrix with one f32 tile and remaining f16 tiles, and include metadata bytes in every size claim.

### [ ] Sparse exceptions {#mixed-sparse-residual}
Depends: #sparse-ops #mixed-representation
Refs: 473, 474, 475, 476

Implement a dense base plus sparse correction or replacement map with canonical unique indices, testing \[120,10]+\[20,2] as base \[0,12] and an i16 replacement 140 at index 0.

### [ ] Guarded replay {#mixed-overflow-replay}
Depends: #checked-widening #mixed-sparse-residual
Refs: 473, 474, 475, 476

Prototype explicit overflow-to-exception policy only for replayable pure operations by preserving original operands and detecting range before narrowing, retaining the default OverflowError policy and refusing replay of side effects.

### [ ] Bounded exceptions {#mixed-capacity}
Depends: #sparse-formats #mixed-overflow-replay
Refs: 473, 474, 475, 476

Use a declared exception capacity or count-and-compact pass and fail or explicitly retry wider storage when it is exceeded, publishing no partial composite result and checking empty and all-exception inputs.

### [ ] Composite algebra {#mixed-algebra}
Depends: #la-basic-gemm #mixed-sparse-residual
Refs: 473, 474, 475, 476

Validate materialization, matvec and matmul with all required correction terms, including cross terms when both operands have exceptions, and refuse applying nonlinear functions separately to additive components.

### [ ] Lost information {#mixed-underflow}
Depends: #fp4-stochastic #mixed-representation
Refs: 473, 474, 475, 476

Measure small-value loss separately from range overflow, proving that an already-zero low-precision operand cannot be recovered without retained original or residual state and comparing explicit stochastic or residual policies.

### [ ] Framework buffers {#mixed-framework}
Depends: #torch-interop-checks #mixed-algebra
Refs: 473, 474, 475, 476

Expose composite storage as explicit base, indices and values in optional Torch custom operators, defining gradients and mutation without claiming a native Torch tensor has heterogeneous element dtypes.

### [ ] Exception cost {#mixed-break-even .benchmark}
Depends: #research-admission #bench-qualified-envelope #mixed-capacity #mixed-framework
Refs: 473, 474, 475, 476

Compare end-to-end error, metadata, compaction, memory and runtime across exception densities against uniform wider storage and stop using the composite representation when it loses the declared objective.
