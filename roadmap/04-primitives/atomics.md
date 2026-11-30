## [~] krn.atomics — Ordering and scope {#atomics}
Gate: Array address spaces and numerical special-value rules established.

### [~] Define one operation contract {#atomic-contract}

#### [~] Ordering validation {#atomic-orders}

#### [~] Scope validation {#atomic-scope}

#### [~] Value cases {#atomic-values}

### [~] CUDA lowering {#atomic-cuda}
Depends: #atomic-orders #atomic-scope #atomic-values

### [-] HIP lowering {#atomic-hip}

DEFERRED (owner, 2026-11-06): returns with the AMD backend (hip-python and FlyDSL)
Depends: #atomic-orders #atomic-scope #atomic-values

### [-] Intel lowering {#atomic-intel}

DEFERRED (owner, 2026-11-06): returns with the Intel backend (llvmlite SPIR-V)
Depends: #atomic-orders #atomic-scope #atomic-values

### [~] Metal lowering {#atomic-metal}

DEFERRED (owner, 2026-11-06): returns with the Apple GPU backend (Mojo)
Depends: #atomic-orders #atomic-scope #atomic-values

### [~] CPU lowering {#atomic-cpu}
Depends: #atomic-orders #atomic-scope #atomic-values

### [~] Contention and publication cases {#atomic-tests}

#### [~] Publication litmus {#atomic-publication}
Depends: #atomic-cpu

#### [x] Deterministic path {#atomic-deterministic}
