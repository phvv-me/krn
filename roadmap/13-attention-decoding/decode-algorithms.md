## [ ] Decode algorithms {#decode-algorithms}

### [ ] Flash-Decoding {#attention-decode-family}

Parallelize over KV only when its occupancy benefit exceeds partial-state and merge costs.

#### [ ] Split KV {#attention-split-kv}
Depends: #attention-state-contract #serve-partial-attention-merge #serve-decode
Refs: 325, 328, 333

#### [ ] Short queries {#attention-short-query}
Depends: #attention-causal-default #attention-jagged-contract #attention-split-kv
Refs: 311, 280, 349

#### [ ] Cascade merge {#attention-cascade}
Depends: #attention-state-contract #serve-partial-attention-merge #serve-shared-page-ownership
Refs: 331, 332

#### [ ] Mixed workloads {#attention-pod}
Depends: #serve-ragged-prefill #attention-split-kv #serve-plan-lifecycle
Refs: 330, 280, 327

#### [ ] FlashDecoding++ {#attention-decodepp .research}
Depends: #attention-split-kv
Refs: 326, 325

### [ ] Jagged attention {#attention-ragged-family}

Treat jagged as packed variable-length representation that composes with dense, split and paged kernels.

#### [ ] Segment loads {#attention-jagged-load}
Depends: #attention-jagged-contract #serve-ragged-prefill
Refs: 281, 329, 334

#### [ ] Length scheduling {#attention-jagged-schedule}
Depends: #attention-jagged-load #serve-plan-lifecycle
Refs: 329, 327, 344
