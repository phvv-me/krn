## [~] Attention kernels {#attention}
Gate: Forward prefill and decode are inference requirements; backward remains separate training work.

### [x] Initial attention {#done-attention}
Refs: 56, 57

An initial attention example exists; serving integration and the planned performance envelope remain unverified.

### [ ] Dense prefill {#perf-attention}
Depends: #num-softmax-nonfinite #reduce-native #serve-version-seal #serve-attention-semantics #serve-numerical-receipts
Refs: 280, 283

Implement tiled dense causal and noncausal forward attention with stable normalization and an optional documented normalization-state output.

- Match serve-attention-semantics fixtures and a dense oracle over rectangular and ragged-tail tiles; no inference requirement depends on backward attention.

### [ ] Partial attention merge {#serve-partial-attention-merge}
Depends: #attention-state-contract #perf-attention
Refs: 283, 280

Expose a stable composition primitive for partial attention states and define the merge order needed by reproducibility requirements.

- Splitting a sequence into partitions agrees numerically with dense attention; repeatability is tested for a fixed partition plan and stronger invariance is explicitly checked or refused.

### [ ] Attention backward {#serve-attention-backward}
Depends: #perf-attention
Refs: 280, 311

Implement and qualify backward attention separately when the training scope admits gradient semantics, saved-state ownership and memory tradeoffs.

### [x] Empty rows {#decision-attention-empty .contract}
Refs: 384, 352

Raise ZeroDivisionError for a final query row with no admissible keys; zero query rows produce an empty result and internal empty partials remain identities.

### [x] Causal shorthand {#decision-attention-causal .contract}
Refs: 384

Use upper-left alignment for causal=True and explicit logical positions for other alignments.

### [x] Natural logs {#decision-attention-log .contract}
Refs: 384

Use natural-log normalization in public partial states by default and allow explicitly tagged base-2 states with conversion.

### [ ] Callback effects {#attention-callback-effects}
Depends: #callable-effects #attention-modifier-contract
Refs: 384, 385, 408

Admit read-only score and boolean-mask kernels with checked exceptions, rejecting writes, allocation and collectives and suppressing score evaluation for logically masked or padded positions.

### [ ] Mask planning {#attention-mask-plan}
Depends: #callable-captures #attention-jagged-contract
Refs: 384, 385, 408

Version the sparse block plan against mask logic, extents, positions and mutable mask data so a code-cache hit cannot reuse stale sparsity after metadata changes.

### [ ] Callback qualification {#attention-callback-backends}
Depends: #backend-admission #attention-callback-effects
Refs: 385, 408

Qualify each compiler for callback captures, shapes and effects separately from forward/backward capabilities, refusing captured-gradient or determinism requirements it cannot satisfy.

### [ ] Flexible attention cases {#attention-callback-cases}
Depends: #attention-empty-default #attention-mask-plan #attention-callback-backends
Refs: 384, 385

Verify causal plus per-head bias, sliding windows, document masks, runtime soft caps, all-masked final rows and an empty first block followed by valid keys.
