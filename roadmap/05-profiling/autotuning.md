## [ ] Autotuning {#autotuning}
Gate: Find a useful schedule within an explicit budget and preserve a correct fallback; learned search follows a working deterministic baseline.

### [ ] User control {#tune-interface}

#### [ ] Search policy {#tune-mode .contract}
Depends: #tune-semantics
Refs: 422, 423

Use reuse by default, off for an explicit or safe heuristic schedule without winner-cache selection, and search for bounded measurements; support global defaults and flat per-kernel overrides while keeping automatic background tuning a later capability.

```python
# Proposed settings spelling; the policy is accepted.
krn.configure(tune="reuse", tune_seconds=2.0, tune_trials=16)

@kernel(tune=True)  # bounded search using inherited budgets
def square(x):
    return x * x

@kernel(tune="search", tune_seconds=1.0, tune_trials=8)
def transform(x, fn):
    return x.map(fn)
```

#### [ ] Tuning report {#tune-report}
Depends: #tune-mode
Refs: 421, 423

Define public TuningMode(StrEnum) and immutable TuningReport records in krn.tuning while keeping searchers under krn.\_internals.tuning, recording selected schedule, cache source, budget consumption, candidate outcomes, correctness evidence and why search stopped.

#### [ ] Existing tuner audit {#tune-current-audit}
Depends: #tune-replay-contract #tune-report
Refs: 422, 421, 423

Replace the library-only dispatcher’s unbounded eager worker creation, shape-bucket winner assumptions and timing-only acceptance through the shared controller, retaining its useful candidate admission and vendor adapters without marking source inspection as hardware verification.

### [ ] Candidate selection {#tune-candidates}

#### [ ] Feasibility pruning {#tune-feasibility}
Depends: #tune-backend-space
Refs: 424, 425, 420

Reject proven illegal resource or divisibility combinations before code generation and check pipeline-dependent limits after compilation, using occupancy estimates only to rank candidates rather than treating a prediction as proof of invalidity.

#### [ ] Useful seeds {#tune-seeds}
Depends: #tune-feasibility #tune-cache-identity
Refs: 426, 427, 428

Start with the known safe schedule, exact cached winners and guarded related-workload hints, consulting NVIDIA matmul heuristics or AMD solution records only within their documented operation and target scope.

#### [ ] Search baseline {#tune-baseline-search}
Depends: #tune-seeds
Refs: 429, 422, 423

Implement bounded finite, random and local-search baselines over the same candidate interface before adding learned ranking, preserving a seeded exploration fraction and the safe candidate when heuristic filtering is uncertain.

#### [ ] Avoid repeated work {#tune-deduplicate}
Depends: #backend-artifact #tune-space
Refs: 420, 423

Canonicalize schedule traces with full semantic identity before compilation and deduplicate identical generated code or artifacts afterward, retaining distinct provenance and checking that callback changes never collide.

#### [ ] Incremental compilation {#tune-compile-reuse}
Depends: #backend-artifact #tune-deduplicate
Refs: 420, 421, 423, 532, 533

Reuse unchanged capture and lowering stages where the adapter supports reliable cache boundaries, invalidating transitive callable or semantic changes and reporting unsupported reuse rather than claiming universal partial compilation. Persist compatible reusable-block artifacts with source, compiler, target and numerical-policy identities; report cold and edited-block rebuild times separately, never reuse process-bound device handles, and keep source/JIT installation sufficient without shipping precompiled krn kernels.

### [ ] Bounded execution {#tune-execution}

#### [ ] Whole search budget {#tune-budget}
Depends: #tune-mode #tune-baseline-search
Refs: 423, 421

Charge proposal, compilation, validation, timing and finalist confirmation to one wall-clock deadline and trial cap, reserving confirmation time and returning the safe or already verified incumbent when no new candidate can finish. Prepare the safe baseline before optional search and report that startup separately; stop submissions at the search deadline without claiming an unpreemptible device launch has been cancelled.

#### [ ] Worker limits {#tune-workers}
Depends: #tune-backend-space #tune-budget
Refs: 421, 423, 419

Compile with bounded CPU and memory concurrency but serialize uncontended timing on each physical device, allowing parallel devices as independent campaigns and preventing a nested upstream tuner from multiplying the remaining budget.

#### [ ] Private measurements {#tune-private-inputs}
Depends: #tune-replay-contract #tune-workers
Refs: 422, 419, 421

Capture the actual device, settings and producer events, isolate all writable aliases and required input state before candidate replay, and keep caller buffers alive without letting tuning mutate or race with application work. Charge snapshots to the memory and search budgets, preserve layout and alignment guards, and fall back without search when safe isolation does not fit.

#### [ ] Failure containment {#tune-worker-failure}
Depends: #tune-workers #tune-private-inputs
Refs: 430, 421, 423

Separate illegal, compile-failed, incorrect, timed-out and cancelled trials, terminate isolated compiler processes when possible and quarantine a device with unresolved work instead of claiming that a timed-out thread stopped its GPU kernel.

#### [ ] Duplicate requests {#tune-inflight}
Depends: #tune-workers #tune-cache-identity
Refs: 423, 421

Coordinate same-key requests with a local lease and shared pending result, test crash recovery and concurrent distinct-key writes, and keep compilation reuse separate from exclusive device measurement access. Use owner epochs and heartbeats so an expired claim cannot publish over a replacement or start a second timer while the first worker still occupies the device.

### [ ] Correctness and timing {#tune-evidence}

#### [ ] Candidate admission {#tune-correctness}
Depends: #tune-semantics #tune-private-inputs
Refs: 422, 421, 420

Require known tiny outputs plus contract-specific adversarial checks before timing and fresh finalist validation afterward, covering ragged lanes, noncontiguous views, aliasing, exceptions and numerical cancellation without treating a single random comparison as proof.

#### [ ] Progressive measurement {#tune-racing}
Depends: #bench-sync #bench-distributions #tune-correctness
Refs: 431, 423, 429

Use cheap measurements to eliminate clearly poor candidates and spend repeated interleaved samples on close finalists, retaining raw samples and uncertainty instead of selecting the luckiest minimum or a fixed universal noise percentage.

#### [ ] Time to benefit {#tune-objective}
Depends: #tune-budget #tune-racing
Refs: 428, 431

Report search overhead and execution latency separately and evaluate total cost C+N×L for declared reuse horizons, keeping latency-only choices distinct from workloads where tuning cannot repay its cost.

```python
# Illustrative arithmetic, not measured krn performance.
extra_tuning_seconds = 2.0
saved_seconds_per_call = 20e-6
break_even_calls = extra_tuning_seconds / saved_seconds_per_call
# About 100_000 subsequent calls recover this search cost.
```

#### [ ] Stable promotion {#tune-promotion}
Depends: #tune-semantics #tune-report #tune-racing
Refs: 423, 422

Promote only a correctly revalidated finalist with a defensible improvement and publish it atomically for future calls, preserving in-flight launches, captured graphs and explicitly pinned or repeatable schedules. If every candidate and the baseline are refused, raise an explained unsupported-case error rather than returning an unverified result.

### [ ] Reusable evidence {#tune-storage}

#### [ ] Exact identity {#tune-cache-identity}
Depends: #backend-artifact #tune-semantics
Refs: 422, 423, 421

Separate code-validity keys from performance records using semantic IR, transitive callbacks, types, exact layout/alignment guards, target, compiler/runtime/library versions and resource envelope, never treating a coarse shape bucket as an exact measured winner.

#### [ ] Guarded transfer {#tune-transfer}
Depends: #tune-feasibility #tune-cache-identity
Refs: 428, 420, 426

Reuse related shape or hardware schedules as candidate priors after legality checks, validate regime boundaries and tails on the destination, and label cross-device suggestions as unmeasured rather than reusing source-device timing.

#### [ ] Trial ledger {#tune-history}
Depends: #tune-report #tune-worker-failure
Refs: 421, 431, 423

Keep failed and censored trials alongside successful samples with source and environment identities, separating intrinsic invalidity from transient contention or memory pressure so temporary failures do not permanently blacklist schedules.

#### [ ] Offline reuse {#tune-lake}
Depends: #tune-inflight #tune-history
Refs: 423, 421, 428

Keep standalone krn usable with a local cache and no network or Mainboard dependency, while optional developer exports use the lake for immutable trial records, resumable claims and shared deduplication without uploading user tensors or source automatically.

### [ ] Search validation {#tune-validation}

#### [ ] Failure cases {#tune-test-cases}
Depends: #tune-worker-failure #tune-inflight #tune-promotion
Refs: 422, 421, 430

Test one surviving candidate, all candidates refused, an in-place increment, duplicated alias inputs, a changed callback, concurrent cache writers, exhausted budget and an unresponsive worker with deterministic fake timing before an owned-device trial.

#### [ ] Anytime comparison {#tune-evaluation}
Depends: #bench-pilot #tune-objective #tune-test-cases
Refs: 431, 428, 429

Extend the three-kernel pilot with cold and warm search curves against heuristic, finite/random, native upstream and learned baselines, measuring all overhead and held-out workloads before adding GEMM and attention when their dependencies exist.

#### [ ] Speed hypothesis {#tune-speed-hypothesis .research}
Depends: #tune-evaluation
Refs: 431, 428, 420

Test whether pruning, reuse and racing halve tuning wall time while staying within five percent of a larger-budget best observed valid kernel on a preregistered suite, reporting per-case failures and uncertainty rather than promising optimality or universal speedup.
