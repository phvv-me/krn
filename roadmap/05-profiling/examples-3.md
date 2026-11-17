## [ ] Examples {#examples-3}

### [ ] Source debugging {#example-3-1}
Depends: #debug-error-sites #example-case-contract #bench-qualified-envelope
Refs: 120, 9, 253, 35, 191, 190, 194

Debug a checked ragged-index failure and show the exact kernel expression and failing logical index.

**Cases.** CPU/CUDA/Metal capability-specific diagnostics; preserve normal exception fallback without Rich.

**Guide.** Publish a self-contained planned guide at [guides/profiling/#example-1](https://krn.dev/guides/profiling/#example-1) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** Measure debug instrumentation overhead against a matched positive control after its success and deliberate failure cases pass, recording completion and resource behavior without optimizing away the checks or demanding arithmetic throughput from a failed computation.

### [ ] Timing anatomy {#example-3-2}
Depends: #bench-workload #bench-semantic-admission #bench-sync #bench-warm #bench-first-result #example-case-contract #bench-qualified-envelope
Refs: 35, 37, 38, 9, 253, 191, 190, 194

Measure cold JIT, warm host launch, transfer and device execution separately for vector addition.

**Cases.** correct synchronization; many repetitions; no first-run cost hidden in warm results.

**Guide.** Publish a self-contained planned guide at [guides/profiling/#example-2](https://krn.dev/guides/profiling/#example-2) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness passes, inspect the generated implementation and qualified profile for this example, compare a semantically matched baseline, and retain the best verified candidate within declared algorithm, precision, memory and search limits.

### [ ] Timeline {#example-3-3}
Depends: #profile-events #example-case-contract #bench-qualified-envelope
Refs: 35, 37, 38, 9, 253, 191, 190, 194

Capture two kernels and a transfer as a correlated CPU/GPU timeline with raw evidence.

**Cases.** missing counters, invalid sentinel, clock-domain conversion and wrap handling; timestamp-only fallback labeled.

**Guide.** Publish a self-contained planned guide at [guides/profiling/#example-3](https://krn.dev/guides/profiling/#example-3) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness passes, inspect the generated implementation and qualified profile for this example, compare a semantically matched baseline, and retain the best verified candidate within declared algorithm, precision, memory and search limits.

### [ ] Optimization report {#example-3-4}
Depends: #bench-families #bench-history #bench-storage #tune-evaluation #example-case-contract #bench-qualified-envelope
Refs: 421, 431, 35, 37, 38, 9, 422, 253, 191, 190, 194

Diagnose a transpose bottleneck, compare one supported manual schedule with a bounded search, and explain when the tuning cost is repaid without changing its correctness envelope.

**Cases.** Verify identical transpose outputs on ragged and strided inputs, an uninstrumented baseline, separate tuning and execution costs, finalist uncertainty and a safe budget-exhaustion fallback.

**Guide.** Publish a self-contained planned guide at [guides/profiling/#example-4](https://krn.dev/guides/profiling/#example-4) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness passes, inspect the generated implementation and qualified profile for this example, compare a semantically matched baseline, and retain the best verified candidate within declared algorithm, precision, memory and search limits.

### [ ] Reproducibility report {#example-3-5}
Depends: #repro-runs #repro-inputs #repro-interpretation #example-case-contract #bench-qualified-envelope
Refs: 35, 37, 38, 9, 253, 191, 190, 194

Measure repeated output bit differences and numerical error for a cancellation-heavy reduction across admitted owned devices.

**Cases.** repeat counts, ULP/error histograms, recorded compiler/kernel policy, profiling separated; report observed variability without universal proof claims.

**Guide.** Publish a self-contained planned guide at [guides/profiling/#example-5](https://krn.dev/guides/profiling/#example-5) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness passes, inspect the generated implementation and qualified profile for this example, compare a semantically matched baseline, and retain the best verified candidate within declared algorithm, precision, memory and search limits.
