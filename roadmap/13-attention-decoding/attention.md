## [~] Attention kernels {#attention}
Gate: Forward prefill and decode are inference requirements; backward remains separate training work.

### [x] Initial attention {#done-attention}
Refs: 56, 57

### [ ] Dense prefill {#perf-attention}
Depends: #num-softmax-nonfinite #reduce-native #serve-version-seal #serve-attention-semantics #serve-numerical-receipts
Refs: 280, 283

### [ ] Partial attention merge {#serve-partial-attention-merge}
Depends: #attention-state-contract #perf-attention
Refs: 283, 280

### [ ] Attention backward {#serve-attention-backward}
Depends: #perf-attention
Refs: 280, 311

### [x] Empty rows {#decision-attention-empty .contract}
Refs: 384, 352

### [x] Causal shorthand {#decision-attention-causal .contract}
Refs: 384

### [x] Natural logs {#decision-attention-log .contract}
Refs: 384

### [ ] Callback effects {#attention-callback-effects}
Depends: #callable-effects #attention-modifier-contract
Refs: 384, 385, 408

### [ ] Mask planning {#attention-mask-plan}
Depends: #callable-captures #attention-jagged-contract
Refs: 384, 385, 408

### [ ] Callback qualification {#attention-callback-backends}
Depends: #backend-admission #attention-callback-effects
Refs: 385, 408

### [ ] Flexible attention cases {#attention-callback-cases}
Depends: #attention-empty-default #attention-mask-plan #attention-callback-backends
Refs: 384, 385
