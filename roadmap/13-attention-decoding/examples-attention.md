## [ ] Examples {#examples-attention}

### [ ] Dense attention {#example-attn-dense}
Depends: #perf-attention #example-case-contract #profile-provider-admission
Refs: 280, 283

### [ ] Causal positions {#example-attn-causal}
Depends: #attention-empty-default #attention-causal-default #example-case-contract #profile-provider-admission
Refs: 314, 311, 315, 316

### [ ] Flexible scores {#example-attn-callback}
Depends: #attention-callback-cases #example-case-contract #profile-provider-admission
Refs: 384, 385

### [ ] Partition state {#example-attn-state}
Depends: #serve-partial-attention-merge #example-case-contract #profile-provider-admission
Refs: 283, 280

### [ ] Attention gradients {#example-attn-gradient}
Depends: #serve-attention-backward #example-case-contract #profile-provider-admission
Refs: 280, 311

### [ ] Paged attention {#example-11-1}
Depends: #serve-paged-attention #example-case-contract #bench-qualified-envelope
Refs: 183, 180, 186, 57, 241, 56, 9, 253, 35, 191, 190, 194

### [ ] Ragged attention {#example-11-3}
Depends: #serve-ragged-prefill #serve-kv-append #example-case-contract #bench-qualified-envelope
Refs: 183, 180, 186, 57, 241, 56, 9, 253, 35, 191, 190, 194

### [ ] Attention state merge {#example-11-4}
Depends: #attention-state-contract #serve-partial-attention-merge #example-case-contract #bench-qualified-envelope
Refs: 56, 57, 9, 253, 35, 191, 190, 194

### [ ] Buffer lifetime {#example-11-5}
Depends: #serve-shared-page-ownership #serve-plan-lifecycle #example-case-contract #bench-qualified-envelope
Refs: 56, 57, 183, 180, 186, 241, 9, 253, 35, 191, 190, 194

### [ ] Sampling boundary {#example-decode-sampling}
Depends: #head-sampling-boundary #serve-token-selection #example-case-contract #profile-provider-admission
Refs: 284, 314, 457
