## [~] krn.atomics — Ordering and scope {#atomics}
Gate: Array address spaces and numerical special-value rules established.
Refs: 28, 29, 104, 105, 106, 26, 112, 27, 32, 33, 90

### [~] Define one operation contract {#atomic-contract}
Refs: 22, 23, 25, 28, 32

#### [~] Ordering validation {#atomic-orders}
Refs: 28, 29, 104, 105, 106, 26, 112, 27, 32, 33, 90, 22, 23, 25, 206

#### [~] Scope validation {#atomic-scope}
Refs: 28, 29, 104, 105, 106, 26, 112, 27, 32, 33, 90, 22, 23, 25, 206

#### [~] Value cases {#atomic-values}
Refs: 28, 29, 104, 105, 106, 26, 112, 27, 32, 33, 90, 22, 23, 25, 206

### [~] CUDA lowering {#atomic-cuda}
Depends: #atomic-orders #atomic-scope #atomic-values
Refs: 28, 29, 104, 105, 106, 26, 112, 27, 32, 33, 90, 22, 23

### [-] HIP lowering {#atomic-hip}

DEFERRED (owner, 2026-11-06): returns with the AMD backend (hip-python and FlyDSL)
Depends: #atomic-orders #atomic-scope #atomic-values
Refs: 28, 29, 104, 105, 106, 26, 112, 27, 32, 33, 90, 25, 113

### [-] Intel lowering {#atomic-intel}

DEFERRED (owner, 2026-11-06): returns with the Intel backend (llvmlite SPIR-V)
Depends: #atomic-orders #atomic-scope #atomic-values
Refs: 28, 29, 104, 105, 106, 26, 112, 27, 32, 33, 90, 31

### [~] Metal lowering {#atomic-metal}

DEFERRED (owner, 2026-11-06): returns with the Apple GPU backend (Mojo)
Depends: #atomic-orders #atomic-scope #atomic-values
Refs: 28, 29, 104, 105, 106, 26, 112, 27, 32, 33, 90

### [~] CPU lowering {#atomic-cpu}
Depends: #atomic-orders #atomic-scope #atomic-values
Refs: 28, 29, 104, 105, 106, 26, 112, 27, 32, 33, 90, 62, 25, 206

### [~] Contention and publication cases {#atomic-tests}
Refs: 34, 28

#### [~] Publication litmus {#atomic-publication}
Depends: #atomic-cpu
Refs: 28, 29, 104, 105, 106, 26, 112, 27, 32, 33, 90, 34

#### [x] Deterministic path {#atomic-deterministic}
Refs: 28, 29, 104, 105, 106, 26, 112, 27, 32, 33, 90, 34
