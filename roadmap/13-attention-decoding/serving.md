## [ ] Kernel qualification {#serving}
Gate: Measure admitted kernels independently of downstream engine selection.

### [ ] Attention evidence {#attention-evidence}

Use workload-matched baselines and keep raw measurements in the Mainboard lake.

#### [ ] Case matrix {#attention-validation-grid}
Depends: #attention-head-contract #attention-jagged-contract #attention-state-contract
Refs: 314, 280, 343, 344

Define a capability matrix crossing phase, lengths, heads, layout, mask, dtype, forward/backward and numerical mode with explicit unsupported cells.

- Cover Q lengths 0,1,7,128 and long prefill; KV lengths 0,1,127,128,129 and long decode; head widths 64,80,128,256 where admitted.
- Include MHA/GQA/MQA, rectangular cross attention, empty mask rows, NaN-poisoned padding, page permutations and ragged empty segments without a wasteful Cartesian-product sweep.

#### [ ] Independent oracle {#attention-reference-cases .verify}
Depends: #attention-validation-grid
Refs: 314, 343, 332

Build a small dense high-precision reference for each exact pattern and test metamorphic equivalence under packing, page permutation and valid partition merges.

- Use higher precision on an admitted CPU reference when a device cannot provide it.
- Report maximum and RMS error, normalized error and nonfinite failures; an approximate algorithm also reports quality loss against original dense inputs.

#### [ ] Language comparison {#attention-language-pairs}
Depends: #bench-semantic-admission #bench-source-size #attention-reference-cases
Refs: 343, 344, 323, 345, 347, 349, 355, 356, 358

Implement matched attention fixtures in krn and available PyTorch, Triton, TileLang, CuTe DSL and vendor baselines with the same semantic and accuracy requirements.

- Separate handwritten source bytes/LOC, generated code, helper dependencies and maintenance complexity.
- Do not compare native approximate math with a stronger reproducibility request as though they were equivalent.

#### [ ] Full cost {#attention-timing}
Depends: #bench-build-clean #bench-throughput #bench-memory-regimes #attention-language-pairs
Refs: 325, 322, 280

Measure cold import/JIT, planning, first result, warm latency, throughput, memory and transfer costs separately and include layout conversions and split merges in operator timing.

- Interleave baseline/candidate runs and report uncertainty on fixed workload buckets.
- No universal performance claim follows from a paper or one favorable sequence length.

#### [ ] Attention guides {#attention-doc-cases}
Depends: #attention-reference-cases
Refs: 343, 344, 281

Publish short self-contained variant guides with exact inputs, expected outputs, capability badges and links to the qualified implementation receipt.

- Keep the five M11 capstones and add focused lessons for skewed jagged lengths, causal decode positions, unequal partition weights and mask composition.
- Mark unexecuted cases planned and publish only approved aggregates or plots, never raw measurements.
