## [~] krn.groups — Cooperative algorithms {#groups}
Gate: Atomic/memory scopes agreed; membership and execution scope remain distinct.

### [~] Define group identity {#group-model}
Refs: 24, 27, 29, 32

#### [~] Width portability {#group-width}
Refs: 24, 27, 29, 32

#### [~] Converged participation {#group-uniform}
Refs: 24, 27, 29, 32

#### [~] Forward progress {#group-progress}
Refs: 24, 27, 29, 32

### [x] Collective primitives {#group-collectives}
Refs: 24, 27, 29, 30, 32

#### [~] CUDA cases {#group-cuda}
Depends: #group-width #group-uniform #group-progress
Refs: 24, 27, 29, 30, 32

#### [-] HIP cases {#group-hip}

DEFERRED (owner, 2026-11-06): returns with the AMD backend (hip-python and FlyDSL)
Depends: #group-width #group-uniform #group-progress
Refs: 24, 27, 29, 30, 32

#### [~] Intel cases {#group-sycl}

DEFERRED (owner, 2026-11-06): returns with the Intel backend (llvmlite SPIR-V)
Depends: #group-width #group-uniform #group-progress
Refs: 24, 27, 29, 30, 32

#### [~] Metal cases {#group-metal}

DEFERRED (owner, 2026-11-06): returns with the Apple GPU backend (Mojo)
Depends: #group-width #group-uniform #group-progress
Refs: 24, 27, 29, 30, 32

#### [~] CPU cases {#group-cpu}
Depends: #group-width #group-uniform #group-progress
Refs: 24, 27, 29, 30, 32

### [~] Collective edge cases {#group-tests}
Refs: 34, 29, 24, 9
