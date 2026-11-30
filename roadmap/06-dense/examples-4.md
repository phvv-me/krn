## [ ] Examples {#examples-4}

### [ ] Batched GEMM {#example-4-2}
Depends: #la-basic-gemm #example-case-contract #bench-qualified-envelope

### [ ] Reusable LU {#example-4-3}
Depends: #la-basic-lu #la-reuse #example-case-contract #bench-qualified-envelope

### [ ] SPD solve {#example-4-4}
Depends: #la-reuse-cholesky #example-case-contract #bench-qualified-envelope

### [ ] Norms and softmax {#example-4-5}
Depends: #la-basic-norm #perf-reductions #example-case-contract #bench-qualified-envelope

### [ ] Strided products {#example-dense-views}
Depends: #layout-ir-abi #la-basic-gemm #example-case-contract #profile-provider-admission
