## [ ] Cache kernels {#cached-attention}

### [ ] Decode {#serve-decode}
Depends: #serve-kv-descriptors #perf-attention
Refs: 280, 281

Implement one-query and short-query attention against existing KV storage without materializing the full score matrix.

- Compare decode to the corresponding dense reference slice for MHA, GQA and MQA on each admitted target.

### [ ] Ragged prefill {#serve-ragged-prefill}
Depends: #serve-kv-descriptors #perf-attention
Refs: 281, 280

Implement packed ragged prefill using explicit query and KV offsets without confusing physical packing with token positions.

- A batch with zero-length, short and long rows preserves causal positions and per-request output boundaries.

### [ ] Paged attention {#serve-paged-attention}
Depends: #serve-kv-descriptors #serve-decode
Refs: 281, 289

Implement attention gathering through the validated page descriptor and preserve logical results under physical page permutation.

- Cross-page lengths and partial final pages agree with contiguous reference outputs under the admitted numerical tolerance.

### [ ] Kernel benchmark {#serve-kernel-benchmark}
Depends: #perf-attention #serve-decode #serve-ragged-prefill #serve-paged-attention #serve-attention-scheduling
Refs: 283, 282

Measure cold compilation, planning and warm execution independently for the supported kernel/shape/precision matrix.

- Record repetitions, uncertainty, memory, transfers and error with compiler/device revisions; unsupported cells remain unknown or refused rather than failed performance scores.

Keep engine throughput and model startup measurements in the downstream study.
