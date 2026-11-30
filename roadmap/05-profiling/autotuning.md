## [ ] Autotuning {#autotuning}
Gate: Find a useful schedule within an explicit budget and preserve a correct fallback; learned search follows a working deterministic baseline.

### [ ] User control {#tune-interface}

#### [ ] Search policy {#tune-mode .contract}
Depends: #tune-semantics

#### [ ] Tuning report {#tune-report}
Depends: #tune-mode

#### [ ] Existing tuner audit {#tune-current-audit}
Depends: #tune-replay-contract #tune-report

### [ ] Candidate selection {#tune-candidates}

#### [ ] Feasibility pruning {#tune-feasibility}
Depends: #tune-backend-space

#### [ ] Useful seeds {#tune-seeds}
Depends: #tune-feasibility #tune-cache-identity

#### [ ] Search baseline {#tune-baseline-search}
Depends: #tune-seeds

#### [ ] Avoid repeated work {#tune-deduplicate}
Depends: #backend-artifact #tune-space

#### [ ] Incremental compilation {#tune-compile-reuse}
Depends: #backend-artifact #tune-deduplicate

### [ ] Bounded execution {#tune-execution}

#### [ ] Whole search budget {#tune-budget}
Depends: #tune-mode #tune-baseline-search

#### [ ] Worker limits {#tune-workers}
Depends: #tune-backend-space #tune-budget

#### [ ] Private measurements {#tune-private-inputs}
Depends: #tune-replay-contract #tune-workers

#### [ ] Failure containment {#tune-worker-failure}
Depends: #tune-workers #tune-private-inputs

#### [ ] Duplicate requests {#tune-inflight}
Depends: #tune-workers #tune-cache-identity

### [ ] Correctness and timing {#tune-evidence}

#### [ ] Candidate admission {#tune-correctness}
Depends: #tune-semantics #tune-private-inputs

#### [ ] Progressive measurement {#tune-racing}
Depends: #bench-sync #bench-distributions #tune-correctness

#### [ ] Time to benefit {#tune-objective}
Depends: #tune-budget #tune-racing

#### [ ] Stable promotion {#tune-promotion}
Depends: #tune-semantics #tune-report #tune-racing

### [ ] Reusable evidence {#tune-storage}

#### [ ] Exact identity {#tune-cache-identity}
Depends: #backend-artifact #tune-semantics

#### [ ] Guarded transfer {#tune-transfer}
Depends: #tune-feasibility #tune-cache-identity

#### [ ] Trial ledger {#tune-history}
Depends: #tune-report #tune-worker-failure

#### [ ] Offline reuse {#tune-lake}
Depends: #tune-inflight #tune-history

### [ ] Search validation {#tune-validation}

#### [ ] Failure cases {#tune-test-cases}
Depends: #tune-worker-failure #tune-inflight #tune-promotion

#### [ ] Anytime comparison {#tune-evaluation}
Depends: #bench-pilot #tune-objective #tune-test-cases

#### [ ] Speed hypothesis {#tune-speed-hypothesis .research}
Depends: #tune-evaluation
