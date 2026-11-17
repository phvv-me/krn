## [ ] Decode algorithms {#decode-algorithms}

### [ ] Flash-Decoding {#attention-decode-family}

Parallelize over KV only when its occupancy benefit exceeds partial-state and merge costs.

#### [ ] Split KV {#attention-split-kv}
Depends: #attention-state-contract #serve-partial-attention-merge #serve-decode
Refs: 325, 328, 333

Implement parallel KV partitions and a stable final merge for single-query decode, selecting splits from measured shape and device cost.

- Compare split counts 1,2,4 and a tail partition; include scratch allocation and the merge launch in timing.
- Use the unequal-partition 14/3 fixture and ensure partitioned reductions obey the requested reproducibility envelope.

#### [ ] Short queries {#attention-short-query}
Depends: #attention-causal-default #attention-jagged-contract #attention-split-kv
Refs: 311, 280, 349

Implement multi-query decode and chunked prefill with explicit absolute positions so a chunk can read the past but not its own future.

- For query positions \[3,4] and keys \[0,1,2,3,4], admit \[0..3] and \[0..4] respectively.
- Compare one-query, short-query and dense schedules rather than assuming a fixed crossover.

#### [ ] Cascade merge {#attention-cascade}
Depends: #attention-state-contract #serve-partial-attention-merge #serve-shared-page-ownership
Refs: 331, 332

Compose shared-prefix and private-suffix attention with correctly weighted states while leaving prefix identity, eviction and request policy to the downstream engine.

- Reusing prefix K/V does not permit reusing query-dependent attention output across different queries.
- Disjoint partitions reconstruct dense attention; overlapping partitions require explicit multiplicity rather than accidental double counting.

#### [ ] Mixed workloads {#attention-pod}
Depends: #serve-ragged-prefill #attention-split-kv #serve-plan-lifecycle
Refs: 330, 280, 327

Evaluate combined prefill/decode scheduling and persistent work queues under one operator contract without introducing a serving scheduler into krn.

- Include queue construction, plan reuse, occupancy imbalance and zero-work entries in correctness and timing.

#### [ ] FlashDecoding++ {#attention-decodepp .research}
Depends: #attention-split-kv
Refs: 326, 325

Study unified-maximum softmax with explicit range checks and stable recomputation before implementing a candidate optimization.

- The paper requires recomputation when scores leave its safe range; never adopt a model-observed score range as a general guarantee.
- An official reusable source release was not established in this review; locate and verify it or implement from the paper with an independent reference.
- Include the guard, failed fast path and recomputation in worst-case latency.

### [ ] Jagged attention {#attention-ragged-family}

Treat jagged as packed variable-length representation that composes with dense, split and paged kernels.

#### [ ] Segment loads {#attention-jagged-load}
Depends: #attention-jagged-contract #serve-ragged-prefill
Refs: 281, 329, 334

Implement packed Q/K/V indexing with separate lengths and logical positions, including safe page-tail loads that cannot introduce masked NaNs.

- Zero-length sequences produce no query rows, and nonempty query rows with zero admitted keys follow the separate empty-row contract.
- Permute physical pages and poison unused storage with NaNs; valid results must remain unchanged without reading inadmissible data.

Qualify contiguous packed segments first; paged gathering is a separate extension requiring its page descriptor and kernel receipts.

#### [ ] Length scheduling {#attention-jagged-schedule}
Depends: #attention-jagged-load #serve-plan-lifecycle
Refs: 329, 327, 344

Compare persistent and bucketed execution across skewed sequence lengths while preserving input order and charging packing and planning costs.

- Test lengths \[2,0,3] and one long sequence among many short ones; compare each segment to an independent dense call.
