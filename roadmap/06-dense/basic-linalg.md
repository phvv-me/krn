## [~] krn.la {#basic-linalg}

### [ ] Dense building blocks {#la-basic}

#### [ ] Batched products {#la-basic-gemm}
Depends: #la-shapes

#### [ ] Stable norms {#la-basic-norm}
Depends: #la-shapes

#### [ ] Triangular solves {#la-basic-trsm-work}

##### [ ] Triangular solve contract {#trsm-contract}
Depends: #la-shapes

##### [ ] Lower triangular solve {#trsm-lower}
Depends: #trsm-contract

##### [ ] Real solve variants {#trsm-real-variants}
Depends: #trsm-lower

##### [ ] Complex solve variants {#trsm-complex}
Depends: #complex-arithmetic #trsm-real-variants

##### [ ] Batched triangular solves {#trsm-batches}
Depends: #trsm-complex #trsm-real-batches

##### [ ] Triangular solves {#la-basic-trsm .verify}
Depends: #trsm-contract #trsm-lower #trsm-real-variants #trsm-complex #trsm-batches

#### [ ] LU factors {#la-basic-lu}
Depends: #la-shapes

#### [ ] Cholesky factors {#la-basic-cholesky}
Depends: #la-shapes

### [ ] Shape contract {#la-shapes}

### [ ] Reusable factors {#la-reuse}
Depends: #trsm-lower #trsm-real-variants #la-basic-lu #trsm-real-batches

### [ ] Baseline evidence {#la-baseline}
Depends: #bench-pairs #la-reuse

### [x] Initial libraries {#done-libraries}

### [ ] Seeded probes {#random-stream}

### [ ] La reuse cholesky {#la-reuse-cholesky}
Depends: #trsm-lower #trsm-real-variants #la-basic-cholesky #trsm-real-batches

### [ ] Complex LU {#la-complex-lu .contract}
Depends: #complex-arithmetic #la-basic-lu #la-reuse

### [ ] Reusable pivoted LU {#lesson-4-1}
Depends: #la-basic-trsm #la-basic-lu #la-reuse

### [ ] Real batches {#trsm-real-batches .contract}
Depends: #layout-algebra #trsm-real-variants
