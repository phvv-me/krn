## [ ] Approximate heads {#approximate-heads}
Gate: Approximate retrieval and low-bit exhaustive scoring are distinct from dense arithmetic and require separate quality evidence.

### [ ] Candidate quality {#head-approximate-quality .research}
Depends: #topk-oracle #ann-exact #ann-graph
Refs: 238, 239, 240, 457

Study the private custom-head paper and qualify CAGRA or RaBitQ candidate generation with recall, agreement, quality and full-workload latency, explicitly recording that rescoring cannot recover omitted IDs.
