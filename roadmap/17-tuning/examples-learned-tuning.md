## [ ] Examples {#examples-learned-tuning}

### [ ] Candidate ranking {#example-tune-ranking}
Depends: #tune-learned-ranking #example-case-contract #profile-provider-admission
Refs: 431, 423, 420

Compare a learned ranking policy with the same deterministic candidate budget.

**Cases.** Retain compile failures and timing noise; report best verified runtime versus search time without access to held-out outcomes.

**Guide.** Publish a self-contained planned guide at [guides/learned-tuning/#example-1](https://krn.dev/guides/learned-tuning/#example-1) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness, compare compilation, memory and total execution cost against the same declared reference using a qualified profiler and a bounded optimization budget.

### [ ] Compile budget {#example-tune-cost}
Depends: #tune-cost-aware #example-case-contract #profile-provider-admission
Refs: 431, 432, 423

Evaluate a cost-aware policy when candidates differ in compilation expense.

**Cases.** A fast-compiling moderate candidate may win a short budget; report the full search trajectory and final measured artifact.

**Guide.** Publish a self-contained planned guide at [guides/learned-tuning/#example-2](https://krn.dev/guides/learned-tuning/#example-2) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness, compare compilation, memory and total execution cost against the same declared reference using a qualified profiler and a bounded optimization budget.

### [ ] Hardware transfer {#example-tune-transfer}
Depends: #tune-hardware-transfer #example-case-contract #profile-provider-admission
Refs: 428, 426, 427, 424, 425

Compare zero-history and calibrated schedule priors on a held-out target.

**Cases.** Only target-admitted candidates run, and an unavailable device gives an unmeasured cell rather than predicted speed evidence.

**Guide.** Publish a self-contained planned guide at [guides/learned-tuning/#example-3](https://krn.dev/guides/learned-tuning/#example-3) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness, compare compilation, memory and total execution cost against the same declared reference using a qualified profiler and a bounded optimization budget.

### [ ] Callback edits {#example-tune-callback}
Depends: #tune-composition #example-case-contract #profile-provider-admission
Refs: 420, 428, 432

Reuse eligible priors after changing an epilogue while revalidating the composed kernel.

**Cases.** An unchanged region may reuse evidence, but new register pressure or errors invalidate whole-kernel performance claims.

**Guide.** Publish a self-contained planned guide at [guides/learned-tuning/#example-4](https://krn.dev/guides/learned-tuning/#example-4) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness, compare compilation, memory and total execution cost against the same declared reference using a qualified profiler and a bounded optimization budget.

### [ ] Backend portfolio {#example-tune-portfolio}
Depends: #tune-portfolio #example-case-contract #profile-provider-admission
Refs: 423, 421

Allocate one total search budget across admitted compiler families.

**Cases.** Account for all compile and validation work and compare with a fixed-backend baseline using the same mathematical contract.

**Guide.** Publish a self-contained planned guide at [guides/learned-tuning/#example-5](https://krn.dev/guides/learned-tuning/#example-5) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness, compare compilation, memory and total execution cost against the same declared reference using a qualified profiler and a bounded optimization budget.
