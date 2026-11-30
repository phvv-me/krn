## [ ] Cache kernels {#cached-attention}

### [ ] Decode {#serve-decode}
Depends: #serve-kv-descriptors #perf-attention

### [ ] Ragged prefill {#serve-ragged-prefill}
Depends: #serve-kv-descriptors #perf-attention

### [ ] Paged attention {#serve-paged-attention}
Depends: #serve-kv-descriptors #serve-decode

### [ ] Kernel benchmark {#serve-kernel-benchmark}
Depends: #perf-attention #serve-decode #serve-ragged-prefill #serve-paged-attention #serve-attention-scheduling
