## [ ] Architecture experiments {#recurrent-evaluation}
Gate: Private research is a source of hypotheses; publish generic fixtures and scoped measurements, not unverified scale claims.

### [ ] Causality {#recurrent-causality .research}
Depends: #execution-model #recurrent-reference
Refs: 511, 435, 512

Specify per-depth cache ownership and prove causal prefix equivalence before reusing a cache across launches.

- Acceptance: Perturb future tokens and verify unchanged earlier outputs; compare full-prefix and incremental decoding; reject stale cache versions and distinguish local/global depth phases.

Start with a small contiguous reference cache; paged serving cache integration requires separate attention receipts.

### [ ] Fusion {#recurrent-fusion .research}
Depends: #bench-qualified-envelope #recurrent-scan #recurrent-causality
Refs: 512, 511

Benchmark fusion within valid dependency boundaries and retain separate launches when fusion increases resource cost.

- Acceptance: Report compile latency, launch count, registers/spills, workspace and forward/backward runtime; compare the same math and layouts rather than assuming one giant kernel wins.

### [ ] Memory {#recurrent-memory .research}
Depends: #recurrent-backward
Refs: 511, 514

Compare activation storage, checkpointing, recomputation and any reversible variant with distinct gradient guarantees.

- Acceptance: Full and checkpointed gradients agree within tolerance; truncated gradients are labelled approximate; reversible reconstruction reports error and can fall back to stored states.

### [ ] Stability {#recurrent-stability .research}
Depends: #research-admission #recurrent-sphere #recurrent-backward
Refs: 513, 511

Measure forward and backward stability separately over declared seeds and recurrence depths.

- Acceptance: Report norm drift, angle distribution, gradient amplification and failures without dropping spiking runs; bounded forward norms must not be labelled a convergence guarantee.

Record the selected baseline precision explicitly; this experiment does not wait for FP4 training or its recipe ledger.

### [ ] Precision {#recurrent-precision .research}
Depends: #fp4-training-baseline #recurrent-backward #recurrent-stability
Refs: 512, 513

Compare precision separately for parameters, forward products, state, data gradients, weight gradients and optimizer state.

- Acceptance: Report actual native or emulated paths and fallback counts; all-FP4 remains a hypothesis; use residual/error checks for each stage.

### [ ] Training {#recurrent-training .research}
Depends: #research-admission #optim-sgd #recurrent-memory #recurrent-stability
Refs: 511, 514, 512

Compare a small recurrent model with non-shared and scan baselines under separately matched parameter, FLOP and wall-clock budgets.

- Acceptance: Measure time to target quality including compilation and failed runs, report seeds and intervals, and separate small pilot evidence from any scale claim.

Establish the FP32/BF16 reference before optional FP4, paged-cache or fusion comparisons.
