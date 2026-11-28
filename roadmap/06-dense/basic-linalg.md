## [~] krn.la {#basic-linalg}
Refs: 110, 114, 115, 122, 123

### [ ] Dense building blocks {#la-basic}
Refs: 110, 114, 115, 122, 123, 125

#### [ ] Batched products {#la-basic-gemm}
Depends: #la-shapes
Refs: 110, 114, 115, 122, 123, 125

#### [ ] Stable norms {#la-basic-norm}
Depends: #la-shapes
Refs: 110, 114, 115, 122, 123, 125, 218, 219

#### [ ] Triangular solves {#la-basic-trsm-work}
Refs: 110, 114, 115, 122, 123, 125, 216

##### [ ] Triangular solve contract {#trsm-contract}
Depends: #la-shapes
Refs: 110, 114, 115, 122, 123, 125, 216

##### [ ] Lower triangular solve {#trsm-lower}
Depends: #trsm-contract
Refs: 110, 114, 115, 122, 123, 125, 216

##### [ ] Real solve variants {#trsm-real-variants}
Depends: #trsm-lower
Refs: 110, 114, 115, 122, 123, 125, 216

##### [ ] Complex solve variants {#trsm-complex}
Depends: #complex-arithmetic #trsm-real-variants
Refs: 110, 114, 115, 122, 123, 125, 216

##### [ ] Batched triangular solves {#trsm-batches}
Depends: #trsm-complex #trsm-real-batches
Refs: 110, 114, 115, 122, 123, 125, 216

##### [ ] Triangular solves {#la-basic-trsm .verify}
Depends: #trsm-contract #trsm-lower #trsm-real-variants #trsm-complex #trsm-batches
Refs: 110, 114, 115, 122, 123, 125, 216

#### [ ] LU factors {#la-basic-lu}
Depends: #la-shapes
Refs: 110, 114, 115, 122, 123, 125, 217

#### [ ] Cholesky factors {#la-basic-cholesky}
Depends: #la-shapes
Refs: 110, 114, 115, 122, 123, 125

### [ ] Shape contract {#la-shapes}
Refs: 110, 114, 115, 122, 123

### [ ] Reusable factors {#la-reuse}
Depends: #trsm-lower #trsm-real-variants #la-basic-lu #trsm-real-batches
Refs: 110, 114, 115, 122, 123, 217, 216

### [ ] Baseline evidence {#la-baseline}
Depends: #bench-pairs #la-reuse
Refs: 110, 114, 115, 122, 123, 125

### [x] Initial libraries {#done-libraries}
Refs: 110, 114, 115, 122, 123

### [ ] Seeded probes {#random-stream}
Refs: 110, 114, 115, 122, 123

### [ ] La reuse cholesky {#la-reuse-cholesky}
Depends: #trsm-lower #trsm-real-variants #la-basic-cholesky #trsm-real-batches
Refs: 95, 216

### [ ] Complex LU {#la-complex-lu .contract}
Depends: #complex-arithmetic #la-basic-lu #la-reuse
Refs: 110, 114, 115, 122, 123, 125, 217

### [ ] Reusable pivoted LU {#lesson-4-1}
Depends: #la-basic-trsm #la-basic-lu #la-reuse
Refs: 95

### [ ] Real batches {#trsm-real-batches .contract}
Depends: #layout-algebra #trsm-real-variants
Refs: 110, 114, 115, 122, 123, 125, 216
