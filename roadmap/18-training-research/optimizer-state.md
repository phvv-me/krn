## [ ] krn.nn.optim {#optimizer-state}
Gate: Optional framework adapters own model training; kernels expose explicit state and effects.

### [ ] Optimizer state {#optim-state-contract}
Depends: #num-ir #num-dispatch #num-opaque #num-emulator-exact #num-emulator-bulk #checked-error-boundary #torch-schema
Refs: 489, 490, 491, 492

Define a shared parameter-group and step-state envelope with runtime arrays, explicit mutation, step count, missing-gradient behavior, dtype/device ownership and checkpoint schema while keeping elementwise and matrix update algorithms separate.

- Case: Plain SGD has no persistent buffer; momentum SGD retains its momentum; Adam has m and v; Muon has momentum plus matrix workspace; all use the same host grouping/receipt interface.
- Failure: Do not advance an accepted step or silently reuse partially mutated state after a checked device failure.

### [ ] SGD update {#optim-sgd}
Depends: #optim-state-contract
Refs: 489

Implement dense SGD with optional momentum and Nesterov as independently named specializations of an elementwise update rule.

- Case: Without momentum or decay, p=\[1,-2], g=\[0.25,-0.5], lr=0.1 gives \[0.975,-1.95].
- Failure: Test no gradient separately from a zero gradient; test momentum initialization and reject incompatible shapes.

### [ ] Adam update {#optim-adam}
Depends: #optim-state-contract
Refs: 490

Implement Adam's first and second moments, bias correction and coupled decay against a pinned PyTorch reference before fusing the update.

- Case: Use a two-step scalar reference with nonzero gradients, explicitly fixed betas and epsilon; retain m, v and step at each boundary.
- Failure: Zero gradient must remain finite for a positive epsilon; sparse gradients and unsupported capturable/differentiable modes must be refused, not ignored.

### [ ] AdamW update {#optim-adamw}
Depends: #optim-adam
Refs: 491, 490

Implement decoupled weight decay and verify its ordering independently of the Adam moment update.

- Case: Toy case p=\[1,-2], g=\[1,-1], lr=0.1, decay=0.1, betas=(0,0), eps=0 gives \[0.89,-1.88]; this deliberate nonzero-gradient fixture is not a recommended training configuration.
- Failure: A coupled-decay Adam update must fail this contract comparison; separately test zero-grad, skipped-grad and resume behavior with ordinary positive epsilon.

### [ ] Grouped updates {#optim-group-fusion}
Depends: #bench-qualified-envelope #optim-adamw
Refs: 489, 491, 493

Batch only parameters with compatible dtype, layout, effects and state schema and compare fused update dispatch against loop and foreach baselines.

- Case: Two parameter tensors of different lengths share one admitted grouped update without being concatenated into a fake common tensor.
- Failure: Preserve aliased/tied parameter semantics; do not update a shared parameter twice or hide packing cost.

### [ ] Resume semantics {#optim-resume}
Depends: #optim-state-contract #optim-adamw
Refs: 491, 494

Verify optimizer, scheduler and RNG state resume reproduces the declared numerical trajectory and document failure recovery when a device update leaves partial writes.

- Case: Compare two uninterrupted steps with one step, save/load, then one step using identical batches and parameters.
- Failure: A mismatched moment dtype, parameter order or step counter must not load silently; a failed step requires explicit recovery rather than publishing a success checkpoint.
