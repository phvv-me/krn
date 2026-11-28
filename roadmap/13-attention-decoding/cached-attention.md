## [ ] Cache kernels {#cached-attention}

### [ ] Decode {#serve-decode}
Depends: #serve-kv-descriptors #perf-attention
Refs: 280, 281

### [ ] Ragged prefill {#serve-ragged-prefill}
Depends: #serve-kv-descriptors #perf-attention
Refs: 281, 280

### [ ] Paged attention {#serve-paged-attention}
Depends: #serve-kv-descriptors #serve-decode
Refs: 281, 289

### [ ] Kernel benchmark {#serve-kernel-benchmark}
Depends: #perf-attention #serve-decode #serve-ragged-prefill #serve-paged-attention #serve-attention-scheduling
Refs: 283, 282
