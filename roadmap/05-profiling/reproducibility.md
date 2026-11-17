## [ ] Accumulation-forest diagnostics {#reproducibility}
Gate: Use the existing study; extract a reviewed interface before adding a core dependency.

### [ ] Define the adapter {#repro-adapter}

Start from the study’s fp.forest, forest_error, forest_reproducibility and exact RNE components. Keep research instruments unchanged and heavy research dependencies optional.

#### [ ] Operation record {#repro-descriptor}
Refs: 35, 37, 38

Bind source/IR identity, logical output coordinates, input bytes, shape/strides, algorithm, precision, storage boundaries, target and software stack.

#### [ ] Evidence record {#repro-evidence}
Refs: 35, 37, 38

Keep recovered trees, coverage/refusals, native output samples, replay identity and acquisition cost. A source snapshot or receipt must accompany a result.

#### [ ] Dependency boundary {#repro-isolation}
Refs: 35, 37, 38

Translate reviewed records into krn’s typed values; do not import the study’s full torch/pydantic environment into the core package.

### [ ] Measure repeated runs {#repro-runs}
Refs: 35, 37, 38

Hold the execution envelope fixed, record distinct native outputs and per-output mismatch frequencies. Separate intra-process repeats from fresh-process and fresh-compilation repeats.

### [ ] Measure vulnerability {#repro-sensitivity}

Change batch, tile, alignment, streams, library choice and target one factor at a time. Report bit mismatches, absolute/relative/ULP differences and downstream changes such as argmax or solver residuals.

#### [ ] Input families {#repro-inputs}
Refs: 35, 37, 38

Include cancellation, wide exponent range, near-ties, near-underflow/overflow, sparse duplicates and real workload samples.

#### [ ] Report uncertainty {#repro-interpretation}
Refs: 35, 37, 38

No observed mismatch is not a proof. Confidence bounds require a stated sampling model; do not assume independent repeated runs or treat synthetic alternate trees as observed execution frequencies.

### [ ] Validate recovery and replay {#repro-replay}
Refs: 5, 3

Check recovered structure against known small kernels and independent arithmetic. Keep input representation, arithmetic, intermediate storage and final output rounding distinct.

#### [ ] Exact route {#repro-exact}
Refs: 5, 3

Use the study’s exact finite-state/RNE route only within its admitted model and complete evidence scope. Preserve refusal conditions.

#### [ ] Empirical route {#repro-empirical}
Refs: 5, 3

Use shared samples for empirical moments/covariance and error decomposition. Label model forecasts separately from observations and exact replay.

#### [ ] Integration cases {#repro-regression}
Refs: 5, 3

Recover two known trees with different rounded outputs; reject incomplete scope; replay held-out inputs; expose cost and unsupported hardware honestly.
