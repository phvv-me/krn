## [ ] Accumulation-forest diagnostics {#reproducibility}
Gate: Use the existing study; extract a reviewed interface before adding a core dependency.

### [ ] Define the adapter {#repro-adapter}

Start from the study’s fp.forest, forest_error, forest_reproducibility and exact RNE components. Keep research instruments unchanged and heavy research dependencies optional.

#### [ ] Operation record {#repro-descriptor}
Refs: 35, 37, 38

#### [ ] Evidence record {#repro-evidence}
Refs: 35, 37, 38

#### [ ] Dependency boundary {#repro-isolation}
Refs: 35, 37, 38

### [ ] Measure repeated runs {#repro-runs}
Refs: 35, 37, 38

### [ ] Measure vulnerability {#repro-sensitivity}

Change batch, tile, alignment, streams, library choice and target one factor at a time. Report bit mismatches, absolute/relative/ULP differences and downstream changes such as argmax or solver residuals.

#### [ ] Input families {#repro-inputs}
Refs: 35, 37, 38

#### [ ] Report uncertainty {#repro-interpretation}
Refs: 35, 37, 38

### [ ] Validate recovery and replay {#repro-replay}
Refs: 5, 3

#### [ ] Exact route {#repro-exact}
Refs: 5, 3

#### [ ] Empirical route {#repro-empirical}
Refs: 5, 3

#### [ ] Integration cases {#repro-regression}
Refs: 5, 3
