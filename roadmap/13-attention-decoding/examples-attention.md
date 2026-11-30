## [ ] Examples {#examples-attention}

### [ ] Dense attention {#example-attn-dense}
Depends: #perf-attention #example-case-contract #profile-provider-admission

### [ ] Causal positions {#example-attn-causal}
Depends: #attention-empty-default #attention-causal-default #example-case-contract #profile-provider-admission

### [ ] Flexible scores {#example-attn-callback}
Depends: #attention-callback-cases #example-case-contract #profile-provider-admission

### [ ] Partition state {#example-attn-state}
Depends: #serve-partial-attention-merge #example-case-contract #profile-provider-admission

### [ ] Attention gradients {#example-attn-gradient}
Depends: #serve-attention-backward #example-case-contract #profile-provider-admission

### [ ] Paged attention {#example-11-1}
Depends: #serve-paged-attention #example-case-contract #bench-qualified-envelope

### [ ] Ragged attention {#example-11-3}
Depends: #serve-ragged-prefill #serve-kv-append #example-case-contract #bench-qualified-envelope

### [ ] Attention state merge {#example-11-4}
Depends: #attention-state-contract #serve-partial-attention-merge #example-case-contract #bench-qualified-envelope

### [ ] Buffer lifetime {#example-11-5}
Depends: #serve-shared-page-ownership #serve-plan-lifecycle #example-case-contract #bench-qualified-envelope

### [ ] Sampling boundary {#example-decode-sampling}
Depends: #head-sampling-boundary #serve-token-selection #example-case-contract #profile-provider-admission
