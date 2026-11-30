## [~] krn.groups — Cooperative algorithms {#groups}
Gate: Atomic/memory scopes agreed; membership and execution scope remain distinct.

### [~] Define group identity {#group-model}

#### [~] Width portability {#group-width}

#### [~] Converged participation {#group-uniform}

#### [~] Forward progress {#group-progress}

### [x] Collective primitives {#group-collectives}

#### [~] CUDA cases {#group-cuda}
Depends: #group-width #group-uniform #group-progress

#### [-] HIP cases {#group-hip}

DEFERRED (owner, 2026-11-06): returns with the AMD backend (hip-python and FlyDSL)
Depends: #group-width #group-uniform #group-progress

#### [~] Intel cases {#group-sycl}

DEFERRED (owner, 2026-11-06): returns with the Intel backend (llvmlite SPIR-V)
Depends: #group-width #group-uniform #group-progress

#### [~] Metal cases {#group-metal}

DEFERRED (owner, 2026-11-06): returns with the Apple GPU backend (Mojo)
Depends: #group-width #group-uniform #group-progress

#### [~] CPU cases {#group-cpu}
Depends: #group-width #group-uniform #group-progress

### [~] Collective edge cases {#group-tests}
