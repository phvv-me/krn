## [ ] krn.la.contour — Sakurai–Sugiura {#contour-solvers}
Gate: Requires complex types, dense/sparse operators, shifted solves, orthogonalization, small eigensolvers and numerical diagnostics.
Refs: 137, 138, 139, 140, 141, 142

### [ ] Sakurai–Sugiura {#la-contour}
Refs: 46

#### [ ] Eigenpair validation {#la-contour-cases}
Refs: 137, 138, 139, 140, 141, 142, 46, 9

#### [ ] Target precision {#la-target-fit}
Refs: 137, 138, 139, 140, 141, 142, 46

### [ ] Choose the first solver {#ss-contract .contract}
Refs: 70

#### [ ] Define results {#ss-result}
Refs: 137, 138, 139, 140, 141, 142, 70, 228

#### [ ] Bound scope {#ss-scope}
Refs: 137, 138, 139, 140, 141, 142, 70

#### [ ] Expose useful controls {#ss-controls}
Refs: 137, 138, 139, 140, 141, 142, 70

### [ ] Complete foundations {#ss-foundation}
Refs: 70

#### [ ] Complex arithmetic {#ss-complex}
Depends: #api-numbers #complex-arithmetic
Refs: 137, 138, 139, 140, 141, 142, 70

#### [ ] Shifted solves {#ss-factor}
Refs: 95, 96

##### [ ] Dense shifts {#ss-dense-factor}
Depends: #la-reuse #la-complex-lu #ss-scope #ss-complex
Refs: 137, 138, 139, 140, 141, 142, 70, 95, 96

##### [ ] Sparse shifts {#ss-sparse-factor}
Depends: #sparse-direct #sparse-complex #ss-scope #ss-complex
Refs: 137, 138, 139, 140, 141, 142, 70, 95, 96

#### [ ] Stable small problems {#ss-small}
Depends: #la-svd #la-small-hermitian #ss-complex
Refs: 137, 138, 139, 140, 141, 142, 70, 95, 96, 228

#### [ ] Mixed precision {#ss-refine}
Depends: #refine-gmres #ss-solves
Refs: 137, 138, 139, 140, 141, 142, 70, 132, 227

### [ ] Build the pipeline {#ss-pipeline}
Refs: 70

#### [ ] Contour and quadrature {#ss-nodes}
Refs: 137, 138, 139, 140, 141, 142, 70, 214

#### [ ] Probe subspace {#ss-probes}
Depends: #random-stream #ss-controls
Refs: 137, 138, 139, 140, 141, 142, 70

#### [ ] Solve shifts {#ss-solves}
Depends: #ss-result #ss-dense-factor #ss-nodes #ss-probes
Refs: 137, 138, 139, 140, 141, 142, 70, 227, 216

#### [ ] Accumulate moments {#ss-moments}
Depends: #acc-rounding #ss-solves
Refs: 137, 138, 139, 140, 141, 142, 70, 197

#### [ ] Project {#ss-project}

Extract a rank-revealing basis from block moments, form Qᴴ A Q and Qᴴ B Q and solve the reduced generalized problem without assuming the projected B is identity.

##### [ ] Moment rank {#ss-rank}
Depends: #ss-small #ss-moments
Refs: 137, 138, 139, 140, 141, 142, 70

##### [ ] Projected matrices {#ss-projected}
Depends: #ss-small #ss-moments #ss-rank
Refs: 137, 138, 139, 140, 141, 142, 70

##### [ ] Reduced solve {#ss-reduced}
Depends: #ss-small #ss-moments #ss-projected
Refs: 137, 138, 139, 140, 141, 142, 70

##### [ ] Vector recovery {#ss-recover}
Depends: #ss-small #ss-moments #ss-reduced
Refs: 137, 138, 139, 140, 141, 142, 70

#### [ ] Filter and adapt {#ss-filter}
Depends: #ss-rank #ss-projected #ss-reduced #ss-recover #ss-residual-contract
Refs: 137, 138, 139, 140, 141, 142, 70

### [ ] Prove the method {#ss-cases}
Refs: 70

#### [ ] Known spectra {#ss-spectrum}
Depends: #ss-filter
Refs: 137, 138, 139, 140, 141, 142, 70

#### [ ] Difficult operators {#ss-difficult}
Depends: #ss-filter
Refs: 137, 138, 139, 140, 141, 142, 70

#### [ ] Check equations {#ss-residual}
Depends: #ss-filter
Refs: 137, 138, 139, 140, 141, 142, 70

#### [ ] Measure tradeoffs {#ss-precision}
Depends: #ss-refine #ss-residual
Refs: 137, 138, 139, 140, 141, 142, 70

### [ ] Scale after correctness {#ss-scale}
Refs: 70

#### [ ] Budget storage {#ss-memory}
Refs: 137, 138, 139, 140, 141, 142, 70

#### [ ] Checkpoint nodes {#ss-resume}
Depends: #ss-moments #ss-memory
Refs: 137, 138, 139, 140, 141, 142, 70, 220

#### [ ] Prove the final goal {#ss-exit}
Depends: #ss-spectrum #ss-difficult #ss-precision #ss-resume #example-9-4
Refs: 137, 138, 139, 140, 141, 142, 70, 96

### [ ] z-Pares {#audit-zpares .research}
Refs: 137, 138, 139, 140, 141, 142

### [ ] Residual contract {#ss-residual-contract}
Refs: 137, 138, 139, 140, 141, 142, 228, 70

### [ ] Generalized contour shifts are complex {#lesson-9-11}
Depends: #ss-solves #ss-reduced #ss-residual-contract
Refs: 96

### [ ] One probe misses repeated multiplicity {#lesson-9-12}
Depends: #ss-result #ss-probes #ss-moments #ss-rank
Refs: 96
