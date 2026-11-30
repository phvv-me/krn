## [ ] Decode algorithms {#decode-algorithms}

### [ ] Flash-Decoding {#attention-decode-family}

Parallelize over KV only when its occupancy benefit exceeds partial-state and merge costs.

#### [ ] Split KV {#attention-split-kv}
Depends: #attention-state-contract #serve-partial-attention-merge #serve-decode

#### [ ] Short queries {#attention-short-query}
Depends: #attention-causal-default #attention-jagged-contract #attention-split-kv

#### [ ] Cascade merge {#attention-cascade}
Depends: #attention-state-contract #serve-partial-attention-merge #serve-shared-page-ownership

#### [ ] Mixed workloads {#attention-pod}
Depends: #serve-ragged-prefill #attention-split-kv #serve-plan-lifecycle

#### [ ] FlashDecoding++ {#attention-decodepp .research}
Depends: #attention-split-kv

### [ ] Jagged attention {#attention-ragged-family}

Treat jagged as packed variable-length representation that composes with dense, split and paged kernels.

#### [ ] Segment loads {#attention-jagged-load}
Depends: #attention-jagged-contract #serve-ragged-prefill

#### [ ] Length scheduling {#attention-jagged-schedule}
Depends: #attention-jagged-load #serve-plan-lifecycle
