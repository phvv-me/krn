## [ ] Examples {#examples-4}

### [ ] Batched GEMM {#example-4-2}
Depends: #la-basic-gemm #example-case-contract #bench-qualified-envelope
Refs: 124, 125, 114, 9, 253, 35, 191, 190, 194

Multiply rectangular batches with independent operand, accumulator and output types.

**Cases.** Cover broadcasting, transposes and ragged K; unsupported precision combinations must refuse explicitly.

**Guide.** Publish a self-contained planned guide at [guides/dense-algebra/#example-1](https://krn.dev/guides/dense-algebra/#example-1) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness passes, inspect the generated implementation and qualified profile for this example, compare a semantically matched baseline, and retain the best verified candidate within declared algorithm, precision, memory and search limits.

### [ ] Reusable LU {#example-4-3}
Depends: #la-basic-lu #la-reuse #example-case-contract #bench-qualified-envelope
Refs: 124, 125, 114, 9, 253, 35, 191, 190, 194

Factor a pivot-requiring nonsingular FP32 matrix once and solve vector and multiple RHS inputs.

**Cases.** Check permutation, factor reconstruction and normalized residuals against independent CPU references.

**Guide.** Publish a self-contained planned guide at [guides/dense-algebra/#example-2](https://krn.dev/guides/dense-algebra/#example-2) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness passes, inspect the generated implementation and qualified profile for this example, compare a semantically matched baseline, and retain the best verified candidate within declared algorithm, precision, memory and search limits.

### [ ] SPD solve {#example-4-4}
Depends: #la-reuse-cholesky #example-case-contract #bench-qualified-envelope
Refs: 124, 125, 114, 9, 253, 35, 191, 190, 194

Factor a known SPD matrix and solve through two triangular operations.

**Cases.** Check both triangle conventions, non-SPD failure and factor residual without diagonal perturbation.

- Input: A=\[\[4,2],\[2,3]], b=\[8,8].
- Expected: L=\[\[2,0],\[1,sqrt(2)]], x=\[1,2]; verify Ax=b and LL^T=A separately; reject non-SPD input.

**Guide.** Publish a self-contained planned guide at [guides/dense-algebra/#example-3](https://krn.dev/guides/dense-algebra/#example-3) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness passes, inspect the generated implementation and qualified profile for this example, compare a semantically matched baseline, and retain the best verified candidate within declared algorithm, precision, memory and search limits.

### [ ] Norms and softmax {#example-4-5}
Depends: #la-basic-norm #perf-reductions #example-case-contract #bench-qualified-envelope
Refs: 124, 125, 114, 9, 253, 35, 191, 190, 194

Compute row norms and stable softmax across ordinary and extreme magnitudes.

**Cases.** Cover empty rows, infinities, tails and explicit accumulation; benchmark only after correctness passes.

**Guide.** Publish a self-contained planned guide at [guides/dense-algebra/#example-4](https://krn.dev/guides/dense-algebra/#example-4) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness passes, inspect the generated implementation and qualified profile for this example, compare a semantically matched baseline, and retain the best verified candidate within declared algorithm, precision, memory and search limits.

### [ ] Strided products {#example-dense-views}
Depends: #layout-ir-abi #la-basic-gemm #example-case-contract #profile-provider-admission
Refs: 110, 114, 115, 122, 123, 125, 61, 32, 26

Multiply admitted positive-stride views without silently materializing them.

**Cases.** A=\[\[1,2],\[3,4]], B=I gives A; transpose-view inputs give A.T, and invalid descriptor bounds raise before dispatch.

**Guide.** Publish a self-contained planned guide at [guides/dense-algebra/#example-5](https://krn.dev/guides/dense-algebra/#example-5) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness, compare compilation, memory and total execution cost against the same declared reference using a qualified profiler and a bounded optimization budget.
