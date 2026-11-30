## [ ] Execution plans {#serving-plans}
Gate: Amortize planning without hiding specialization or lifetime changes.

### [ ] Plan lifecycle {#serve-plan-lifecycle}
Depends: #serve-kv-descriptors #serve-numerical-receipts #serve-paged-attention

### [ ] Graph replay {#serve-graph-replay}
Depends: #specialization-budget #serve-plan-lifecycle

### [ ] Attention scheduling {#serve-attention-scheduling}
Depends: #serve-numerical-receipts #attention-split-kv #attention-pod #serve-plan-lifecycle
