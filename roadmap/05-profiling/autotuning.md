## [ ] Autotuning {#autotuning}
Gate: Find a useful schedule within an explicit budget and preserve a correct fallback; learned search follows a working deterministic baseline.

### [ ] User control {#tune-interface}

#### [ ] Search policy {#tune-mode .contract}
Depends: #tune-semantics
Refs: 422, 423

#### [ ] Tuning report {#tune-report}
Depends: #tune-mode
Refs: 421, 423

#### [ ] Existing tuner audit {#tune-current-audit}
Depends: #tune-replay-contract #tune-report
Refs: 422, 421, 423

### [ ] Candidate selection {#tune-candidates}

#### [ ] Feasibility pruning {#tune-feasibility}
Depends: #tune-backend-space
Refs: 424, 425, 420

#### [ ] Useful seeds {#tune-seeds}
Depends: #tune-feasibility #tune-cache-identity
Refs: 426, 427, 428

#### [ ] Search baseline {#tune-baseline-search}
Depends: #tune-seeds
Refs: 429, 422, 423

#### [ ] Avoid repeated work {#tune-deduplicate}
Depends: #backend-artifact #tune-space
Refs: 420, 423

#### [ ] Incremental compilation {#tune-compile-reuse}
Depends: #backend-artifact #tune-deduplicate
Refs: 420, 421, 423, 532, 533

### [ ] Bounded execution {#tune-execution}

#### [ ] Whole search budget {#tune-budget}
Depends: #tune-mode #tune-baseline-search
Refs: 423, 421

#### [ ] Worker limits {#tune-workers}
Depends: #tune-backend-space #tune-budget
Refs: 421, 423, 419

#### [ ] Private measurements {#tune-private-inputs}
Depends: #tune-replay-contract #tune-workers
Refs: 422, 419, 421

#### [ ] Failure containment {#tune-worker-failure}
Depends: #tune-workers #tune-private-inputs
Refs: 430, 421, 423

#### [ ] Duplicate requests {#tune-inflight}
Depends: #tune-workers #tune-cache-identity
Refs: 423, 421

### [ ] Correctness and timing {#tune-evidence}

#### [ ] Candidate admission {#tune-correctness}
Depends: #tune-semantics #tune-private-inputs
Refs: 422, 421, 420

#### [ ] Progressive measurement {#tune-racing}
Depends: #bench-sync #bench-distributions #tune-correctness
Refs: 431, 423, 429

#### [ ] Time to benefit {#tune-objective}
Depends: #tune-budget #tune-racing
Refs: 428, 431

#### [ ] Stable promotion {#tune-promotion}
Depends: #tune-semantics #tune-report #tune-racing
Refs: 423, 422

### [ ] Reusable evidence {#tune-storage}

#### [ ] Exact identity {#tune-cache-identity}
Depends: #backend-artifact #tune-semantics
Refs: 422, 423, 421

#### [ ] Guarded transfer {#tune-transfer}
Depends: #tune-feasibility #tune-cache-identity
Refs: 428, 420, 426

#### [ ] Trial ledger {#tune-history}
Depends: #tune-report #tune-worker-failure
Refs: 421, 431, 423

#### [ ] Offline reuse {#tune-lake}
Depends: #tune-inflight #tune-history
Refs: 423, 421, 428

### [ ] Search validation {#tune-validation}

#### [ ] Failure cases {#tune-test-cases}
Depends: #tune-worker-failure #tune-inflight #tune-promotion
Refs: 422, 421, 430

#### [ ] Anytime comparison {#tune-evaluation}
Depends: #bench-pilot #tune-objective #tune-test-cases
Refs: 431, 428, 429

#### [ ] Speed hypothesis {#tune-speed-hypothesis .research}
Depends: #tune-evaluation
Refs: 431, 428, 420
