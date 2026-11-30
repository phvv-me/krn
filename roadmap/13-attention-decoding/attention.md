## [~] Attention kernels {#attention}
Gate: Forward prefill and decode are inference requirements; backward remains separate training work.

### [x] Initial attention {#done-attention}

### [ ] Dense prefill {#perf-attention}
Depends: #num-softmax-nonfinite #reduce-native #serve-version-seal #serve-attention-semantics #serve-numerical-receipts

### [ ] Partial attention merge {#serve-partial-attention-merge}
Depends: #attention-state-contract #perf-attention

### [ ] Attention backward {#serve-attention-backward}
Depends: #perf-attention

### [x] Empty rows {#decision-attention-empty .contract}

### [x] Causal shorthand {#decision-attention-causal .contract}

### [x] Natural logs {#decision-attention-log .contract}

### [ ] Callback effects {#attention-callback-effects}
Depends: #callable-effects #attention-modifier-contract

### [ ] Mask planning {#attention-mask-plan}
Depends: #callable-captures #attention-jagged-contract

### [ ] Callback qualification {#attention-callback-backends}
Depends: #backend-admission #attention-callback-effects

### [ ] Flexible attention cases {#attention-callback-cases}
Depends: #attention-empty-default #attention-mask-plan #attention-callback-backends
