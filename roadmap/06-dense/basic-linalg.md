## [~] krn.la {#basic-linalg}

### [ ] Dense building blocks {#la-basic}

#### [~] Batched products {#la-basic-gemm}
Depends: #la-shapes

`lib.matmul` and batched `ein` share one tiled product. On the M4 Pro, FP16, BF16 and
FP32 products passed on the CPU and Metal, including transposed matrices, empty dimensions
and FP32 destinations. The same 16 tests passed on the Linux GB10 CPU. On the M4 Pro, all six
small leaderboard cells matched the oracle. The final run flagged timing drift in every cell.
NVIDIA also has a strided cuBLAS candidate for these types and FP64. The portable kernel built
six SM90a binaries covering both same-type and FP32 destinations.
Replay on Grace, whole Hopper and each MIG profile, including FP64 where supported.
[Regression and Hopper builds](../../evidence/bench/leaderboard/stacked-products/)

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
