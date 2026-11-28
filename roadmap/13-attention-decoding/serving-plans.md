## [ ] Execution plans {#serving-plans}
Gate: Amortize planning without hiding specialization or lifetime changes.

### [ ] Plan lifecycle {#serve-plan-lifecycle}
Depends: #serve-kv-descriptors #serve-numerical-receipts #serve-paged-attention
Refs: 280, 283

### [ ] Graph replay {#serve-graph-replay}
Depends: #specialization-budget #serve-plan-lifecycle
Refs: 280, 294, 295

### [ ] Attention scheduling {#serve-attention-scheduling}
Depends: #serve-numerical-receipts #attention-split-kv #attention-pod #serve-plan-lifecycle
Refs: 283, 280
