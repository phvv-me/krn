## [ ] Execution plans {#serving-plans}
Gate: Amortize planning without hiding specialization or lifetime changes.

### [ ] Plan lifecycle {#serve-plan-lifecycle}
Depends: #serve-kv-descriptors #serve-numerical-receipts #serve-paged-attention
Refs: 280, 283

Specify plan inputs, workspace requirements, invalidation, device ownership and concurrent-use rules separately from execution.

- Changing page count, admitted shape bucket, device or precision either rebuilds the plan or returns an explained incompatibility.

### [ ] Graph replay {#serve-graph-replay}
Depends: #specialization-budget #serve-plan-lifecycle
Refs: 280, 294, 295

Add a backend-neutral replay capability with explicit graph capture eligibility and eager fallback rather than making CUDA graphs universal.

- Replays with changed legal tensor contents preserve bindings, and unsupported allocation or metadata changes trigger replanning or eager execution without stale outputs.

### [ ] Attention scheduling {#serve-attention-scheduling}
Depends: #serve-numerical-receipts #attention-split-kv #attention-pod #serve-plan-lifecycle
Refs: 283, 280

Compare split-KV and fused mixed prefill/decode schedules behind the same semantic API while recording merge order and planning overhead.

- A tuning choice improves measured total cost for its shape bucket without silently weakening the requested numerical guarantee.
