## [~] krn.math — Reductions and accumulators {#reductions}
Gate: M1 policies agreed; group semantics available.

### [~] Native cooperative tree {#reduce-native}
Depends: #group-cuda #group-metal #group-cpu
Refs: 61, 32, 26

### [x] Repeatable tree {#reduce-repeatable}
Depends: #num-ir #reduce-native
Refs: 61, 32, 26

### [~] Portable reduction subset {#reduce-portable}
Refs: 3, 5, 1

#### [~] Canonical tree {#reduce-canonical}
Depends: #num-shape-case #num-padding-case
Refs: 3, 5, 1

#### [x] Order-independent candidate {#reduce-accumulator}
Depends: #num-denormals
Refs: 3, 5, 1

#### [x] Special values {#reduce-special}
Refs: 3, 5, 1

#### [~] Cost comparison {#reduce-cost}
Refs: 3, 5, 1

### [x] Flexible accumulation {#accumulation}

Preserve dot(acc=...), reductions(dtype=..., acc=...) and matmul(accumulate=...); dtype controls result and default accumulation, while explicit acc independently overrides intermediate precision.

#### [x] Intermediate rounding {#acc-rounding}
Refs: 61, 32, 26, 265, 268

#### [x] Native or composed {#acc-mapping}
Depends: #acc-defaults #acc-rounding
Refs: 61, 32, 26, 265, 268

#### [x] Accuracy cases {#acc-cases}
Depends: #acc-mapping
Refs: 61, 32, 26, 9
