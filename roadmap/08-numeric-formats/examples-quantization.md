## [ ] Examples {#examples-quantization}

### [ ] Quantization round trip {#example-4-1}
Depends: #quant-integer-i8 #quant-integer-axis #quant-integer-packed #quant-integer #quant-fp8 #quant-block #example-case-contract #bench-qualified-envelope
Refs: 124, 125, 114, 9, 253, 35, 191, 190, 194

Demonstrate unscaled FP16/BF16 conversion and explicitly scaled admitted FP8/FP4 codecs with reconstruction errors and unsupported-target diagnostics.

**Build.** Demonstrate unscaled FP16/BF16 conversion and explicitly scaled admitted FP8/FP4 codecs with reconstruction errors and unsupported target diagnostics.

**Cases.** Cover zeros, clipping, NaNs, tails and scale metadata; compare error against original values and exact encoding rules.

**Guide.** Publish a self-contained planned guide at [guides/quantization/#example-1](https://krn.dev/guides/quantization/#example-1) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness passes, inspect the generated implementation and qualified profile for this example, compare a semantically matched baseline, and retain the best verified candidate within declared algorithm, precision, memory and search limits.

### [ ] Axis scales {#example-quant-axis}
Depends: #quant-integer-axis #example-case-contract #profile-provider-admission
Refs: 209

Encode a two-row matrix with explicit per-axis scales and reconstruct each row.

**Cases.** With zero points 0 and scales \[1,2], \[\[1,2],\[2,4]] encodes \[\[1,2],\[1,2]] and reconstructs the input; wrong scale shape raises.

**Guide.** Publish a self-contained planned guide at [guides/quantization/#example-2](https://krn.dev/guides/quantization/#example-2) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness, compare compilation, memory and total execution cost against the same declared reference using a qualified profiler and a bounded optimization budget.

### [ ] Packed tail {#example-quant-pack}
Depends: #quant-integer-packed #example-case-contract #profile-provider-admission
Refs: 209

Round-trip an admitted signed packed format with an odd element count.

**Cases.** Decode exactly the original three admitted integers, ignore padding as data, and reject incompatible bit order or corrupt length metadata.

**Guide.** Publish a self-contained planned guide at [guides/quantization/#example-3](https://krn.dev/guides/quantization/#example-3) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness, compare compilation, memory and total execution cost against the same declared reference using a qualified profiler and a bounded optimization budget.

### [ ] FP8 boundary {#example-quant-fp8}
Depends: #quant-fp8 #example-case-contract #profile-provider-admission
Refs: 124, 125, 114

Compare encoded values and reconstructed errors with an independent bit-level reference.

**Cases.** Cover zero, one, boundary ties, overflow and the chosen special-value policy; no native-product claim follows from codec success.

**Guide.** Publish a self-contained planned guide at [guides/quantization/#example-4](https://krn.dev/guides/quantization/#example-4) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness, compare compilation, memory and total execution cost against the same declared reference using a qualified profiler and a bounded optimization budget.

### [ ] Packed product {#example-quant-product}
Depends: #quant-products #example-case-contract #profile-provider-admission
Refs: 124, 125, 114

Compare a packed product with multiplication of its reconstructed operands.

**Cases.** For admitted exactly representable tiny operands, match the reconstruction reference and record conversion, scale and packing cost separately.

**Guide.** Publish a self-contained planned guide at [guides/quantization/#example-5](https://krn.dev/guides/quantization/#example-5) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness, compare compilation, memory and total execution cost against the same declared reference using a qualified profiler and a bounded optimization budget.

### [ ] Function domains {#example-science-domains}
Depends: #special-function-domains #example-case-contract #profile-provider-admission
Refs: 236, 404

Publish a family-level support ledger with representative domain and stability cases.

**Cases.** Distinguish ordinary, scaled and logarithmic forms and show checked invalid-input behavior; do not label the ledger as complete SciPy parity.

**Guide.** Publish a self-contained planned guide at [guides/scientific-math/#example-1](https://krn.dev/guides/scientific-math/#example-1) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness, compare compilation, memory and total execution cost against the same declared reference using a qualified profiler and a bounded optimization budget.

### [ ] Scaled functions {#example-science-scaled}
Depends: #special-i0 #special-i0e #example-case-contract #profile-provider-admission
Refs: 210, 211, 212

Demonstrate why a directly scaled function can remain finite when its unscaled counterpart overflows.

**Cases.** Use i0/i0e on \[0,-1,1,1000] as one case: value 1 at zero, evenness and finite scaled output at large magnitude.

**Guide.** Publish a self-contained planned guide at [guides/scientific-math/#example-2](https://krn.dev/guides/scientific-math/#example-2) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness, compare compilation, memory and total execution cost against the same declared reference using a qualified profiler and a bounded optimization budget.

### [ ] Sampled integral {#example-science-samples}
Depends: #integrate-trapezoid #example-case-contract #profile-provider-admission
Refs: 213, 197

Integrate ordered samples without sorting the input axis.

**Cases.** For x=y=\[0,1,3], trapezoidal integration gives 4.5; reversing both arrays gives -4.5.

**Guide.** Publish a self-contained planned guide at [guides/scientific-math/#example-3](https://krn.dev/guides/scientific-math/#example-3) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness, compare compilation, memory and total execution cost against the same declared reference using a qualified profiler and a bounded optimization budget.

### [ ] Callable integral {#example-science-callable}
Depends: #integrate-callback #example-case-contract #profile-provider-admission
Refs: 214, 222

Integrate a typed pure callback with explicit nodes, weights and accumulation.

**Cases.** Two-point Gauss quadrature integrates x\*x on \[0,1] to 1/3 within its tolerance; reversed limits change the sign.

**Guide.** Publish a self-contained planned guide at [guides/scientific-math/#example-4](https://krn.dev/guides/scientific-math/#example-4) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness, compare compilation, memory and total execution cost against the same declared reference using a qualified profiler and a bounded optimization budget.

### [ ] Bounded refinement {#example-science-convergence}
Depends: #integrate-adaptive-study #example-case-contract #profile-provider-admission
Refs: 215, 222

Compare a bounded adaptive quadrature prototype with a fixed-order reference.

**Cases.** A smooth polynomial converges under the declared estimator; an exhausted evaluation budget reports nonconvergence rather than a fabricated accurate result.

**Guide.** Publish a self-contained planned guide at [guides/scientific-math/#example-5](https://krn.dev/guides/scientific-math/#example-5) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness, compare compilation, memory and total execution cost against the same declared reference using a qualified profiler and a bounded optimization budget.
