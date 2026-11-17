## [ ] Dense kernels {#dense-performance}

### [ ] CPU zero-cost work {#perf-cpu}
Refs: 124, 125, 114

Remove redundant loop levels/guards and enable safe vectorization. Keep ordered scalar loops ordered when the contract requires it.

### [ ] Softmax and norms {#perf-reductions}
Depends: #reduce-native #bench-sync #bench-warm #bench-build-clean #bench-first-result #bench-build-incremental #bench-throughput #bench-pairs #bench-distributions #bench-memory-regimes #bench-fair #bench-vendor-costs #bench-source-size #bench-artifact-size #bench-maintenance
Refs: 124, 125, 114

Use cooperative reductions, avoid repeated exponentials and handle ragged valid counts.

### [ ] GEMM {#perf-gemm}
Depends: #acc-mapping #bench-sync #bench-warm #bench-build-clean #bench-first-result #bench-build-incremental #bench-throughput #bench-pairs #bench-distributions #bench-memory-regimes #bench-fair #bench-vendor-costs #bench-source-size #bench-artifact-size #bench-maintenance
Refs: 124, 125, 114

Reduce register pressure and scalar epilogue stores, improve Apple staging/f32 paths and justify newer instructions with measured gains.

### [ ] Retain performance goals {#perf-targets}
Refs: 124, 125, 114

Softmax ≤1.2× handwritten latency; f16 GEMM ≤1.05× cuBLASLt/MLX; attention ≤1.3× matched vendor latency and fewer than 30 algorithm lines; CPU ≤1.05× a handwritten LLVM IR kernel. Long-term goal: parity. These remain goals, not current claims.
