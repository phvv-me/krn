## [~] krn.math — Reductions and accumulators {#reductions}
Gate: M1 policies agreed; group semantics available.

### [~] Native cooperative tree {#reduce-native}
Depends: #group-cuda #group-metal #group-cpu

### [x] Repeatable tree {#reduce-repeatable}
Depends: #num-ir #reduce-native

### [~] Portable reduction subset {#reduce-portable}

#### [~] Canonical tree {#reduce-canonical}
Depends: #num-shape-case #num-padding-case

#### [x] Order-independent candidate {#reduce-accumulator}
Depends: #num-denormals

#### [x] Special values {#reduce-special}

#### [~] Cost comparison {#reduce-cost}

### [x] Flexible accumulation {#accumulation}

Preserve dot(acc=...), reductions(dtype=..., acc=...) and matmul(accumulate=...); dtype controls result and default accumulation, while explicit acc independently overrides intermediate precision.

#### [x] Intermediate rounding {#acc-rounding}

#### [x] Native or composed {#acc-mapping}
Depends: #acc-defaults #acc-rounding

#### [x] Accuracy cases {#acc-cases}
Depends: #acc-mapping
