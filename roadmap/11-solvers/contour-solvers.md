## [ ] krn.la.contour — Sakurai–Sugiura {#contour-solvers}
Gate: Requires complex types, dense/sparse operators, shifted solves, orthogonalization, small eigensolvers and numerical diagnostics.

### [ ] Sakurai–Sugiura {#la-contour}

#### [ ] Eigenpair validation {#la-contour-cases}

#### [ ] Target precision {#la-target-fit}

### [ ] Choose the first solver {#ss-contract .contract}

#### [ ] Define results {#ss-result}

#### [ ] Bound scope {#ss-scope}

#### [ ] Expose useful controls {#ss-controls}

### [ ] Complete foundations {#ss-foundation}

#### [ ] Complex arithmetic {#ss-complex}
Depends: #api-numbers #complex-arithmetic

#### [ ] Shifted solves {#ss-factor}

##### [ ] Dense shifts {#ss-dense-factor}
Depends: #la-reuse #la-complex-lu #ss-scope #ss-complex

##### [ ] Sparse shifts {#ss-sparse-factor}
Depends: #sparse-direct #sparse-complex #ss-scope #ss-complex

#### [ ] Stable small problems {#ss-small}
Depends: #la-svd #la-small-hermitian #ss-complex

#### [ ] Mixed precision {#ss-refine}
Depends: #refine-gmres #ss-solves

### [ ] Build the pipeline {#ss-pipeline}

#### [ ] Contour and quadrature {#ss-nodes}

#### [ ] Probe subspace {#ss-probes}
Depends: #random-stream #ss-controls

#### [ ] Solve shifts {#ss-solves}
Depends: #ss-result #ss-dense-factor #ss-nodes #ss-probes

#### [ ] Accumulate moments {#ss-moments}
Depends: #acc-rounding #ss-solves

#### [ ] Project {#ss-project}

Extract a rank-revealing basis from block moments, form Qᴴ A Q and Qᴴ B Q and solve the reduced generalized problem without assuming the projected B is identity.

##### [ ] Moment rank {#ss-rank}
Depends: #ss-small #ss-moments

##### [ ] Projected matrices {#ss-projected}
Depends: #ss-small #ss-moments #ss-rank

##### [ ] Reduced solve {#ss-reduced}
Depends: #ss-small #ss-moments #ss-projected

##### [ ] Vector recovery {#ss-recover}
Depends: #ss-small #ss-moments #ss-reduced

#### [ ] Filter and adapt {#ss-filter}
Depends: #ss-rank #ss-projected #ss-reduced #ss-recover #ss-residual-contract

### [ ] Prove the method {#ss-cases}

#### [ ] Known spectra {#ss-spectrum}
Depends: #ss-filter

#### [ ] Difficult operators {#ss-difficult}
Depends: #ss-filter

#### [ ] Check equations {#ss-residual}
Depends: #ss-filter

#### [ ] Measure tradeoffs {#ss-precision}
Depends: #ss-refine #ss-residual

### [ ] Scale after correctness {#ss-scale}

#### [ ] Budget storage {#ss-memory}

#### [ ] Checkpoint nodes {#ss-resume}
Depends: #ss-moments #ss-memory

#### [ ] Prove the final goal {#ss-exit}
Depends: #ss-spectrum #ss-difficult #ss-precision #ss-resume #example-9-4

### [ ] z-Pares {#audit-zpares .research}

### [ ] Residual contract {#ss-residual-contract}

### [ ] Generalized contour shifts are complex {#lesson-9-11}
Depends: #ss-solves #ss-reduced #ss-residual-contract

### [ ] One probe misses repeated multiplicity {#lesson-9-12}
Depends: #ss-result #ss-probes #ss-moments #ss-rank
