## [ ] Examples {#examples-4}

### [ ] Batched GEMM {#example-4-2}
Depends: #la-basic-gemm #example-case-contract #bench-qualified-envelope
Refs: 124, 125, 114, 9, 253, 35, 191, 190, 194

### [ ] Reusable LU {#example-4-3}
Depends: #la-basic-lu #la-reuse #example-case-contract #bench-qualified-envelope
Refs: 124, 125, 114, 9, 253, 35, 191, 190, 194

### [ ] SPD solve {#example-4-4}
Depends: #la-reuse-cholesky #example-case-contract #bench-qualified-envelope
Refs: 124, 125, 114, 9, 253, 35, 191, 190, 194

### [ ] Norms and softmax {#example-4-5}
Depends: #la-basic-norm #perf-reductions #example-case-contract #bench-qualified-envelope
Refs: 124, 125, 114, 9, 253, 35, 191, 190, 194

### [ ] Strided products {#example-dense-views}
Depends: #layout-ir-abi #la-basic-gemm #example-case-contract #profile-provider-admission
Refs: 110, 114, 115, 122, 123, 125, 61, 32, 26
