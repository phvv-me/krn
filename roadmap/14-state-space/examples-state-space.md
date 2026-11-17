## [ ] Examples {#examples-state-space}

### [ ] Affine scan {#example-ssm-affine}
Depends: #scan-affine-contract #example-case-contract #profile-provider-admission
Refs: 435, 438

Check a small sequential recurrence against its admitted associative composition.

**Cases.** x0=1, a=\[2,3], b=\[1,4] gives \[3,13]; state-dependent coefficients cannot be silently treated as independent.

**Guide.** Publish a self-contained planned guide at [guides/state-space/#example-1](https://krn.dev/guides/state-space/#example-1) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness, compare compilation, memory and total execution cost against the same declared reference using a qualified profiler and a bounded optimization budget.

### [ ] Selective recurrence {#example-ssm-mamba1}
Depends: #ssm-mamba1-reference #ssm-mamba1-prefill #ssm-mamba1-step #example-case-contract #profile-provider-admission
Refs: 435, 436

Translate the pinned Mamba 1 reference before a parallel schedule.

**Cases.** One prefill and repeated step calls on the same tiny input produce matching outputs and final state, including reset and empty input.

**Guide.** Publish a self-contained planned guide at [guides/state-space/#example-2](https://krn.dev/guides/state-space/#example-2) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness, compare compilation, memory and total execution cost against the same declared reference using a qualified profiler and a bounded optimization budget.

### [ ] SSD chunks {#example-ssm-mamba2}
Depends: #ssm-mamba2-reference #ssm-mamba2-prefill #ssm-mamba2-step #example-case-contract #profile-provider-admission
Refs: 437, 438

Compare Mamba 2 serial, chunked and decode forms using one declared state convention.

**Cases.** Change chunk size across ragged tails without losing state or changing the accepted numerical envelope.

**Guide.** Publish a self-contained planned guide at [guides/state-space/#example-3](https://krn.dev/guides/state-space/#example-3) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness, compare compilation, memory and total execution cost against the same declared reference using a qualified profiler and a bounded optimization budget.

### [ ] Rotary state {#example-ssm-mamba3}
Depends: #ssm-mamba3-reference #ssm-mamba3-siso #example-case-contract #profile-provider-admission
Refs: 439, 440, 441

Qualify one pinned Mamba 3 SISO configuration before MIMO expansion.

**Cases.** Compare the declared rotary/trapezoidal state update with the source reference; unsupported state layouts raise.

**Guide.** Publish a self-contained planned guide at [guides/state-space/#example-4](https://krn.dev/guides/state-space/#example-4) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness, compare compilation, memory and total execution cost against the same declared reference using a qualified profiler and a bounded optimization budget.

### [ ] State gradients {#example-ssm-gradients}
Depends: #ssm-mamba1-gradients #example-case-contract #profile-provider-admission
Refs: 436, 440

Compare admitted prefill backward with the reference and document cache mutation boundaries.

**Build.** Qualify Mamba 1 prefill backward against its own reference without waiting for Mamba 2 or Mamba 3 training support.

**Cases.** A tiny finite-difference/autograd fixture checks input and parameter gradients; decode cache mutation does not imply a supported training derivative.

**Guide.** Publish a self-contained planned guide at [guides/state-space/#example-5](https://krn.dev/guides/state-space/#example-5) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness, compare compilation, memory and total execution cost against the same declared reference using a qualified profiler and a bounded optimization budget.
