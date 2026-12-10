## [~] krn.runtime {#runtime-core}

### [~] Close compiler/runtime reports {#runtime-audit}

Reproduce CPU tile-barrier staleness, struct/import duplication, cooperative launch admission and cache/graph eviction issues. Fix or explain refusal; do not mark a report resolved without a case.

#### [x] Barrier metadata {#runtime-barrier}

#### [~] Struct capture {#runtime-struct-import}

#### [~] Cooperative admission {#runtime-cooperative-admission}

#### [~] Cache eviction {#runtime-eviction}

CPU graph replay retains the compiled kernels and their bound allocations. Each replay calls
one native entry and runs complete grids in order on the calling thread. Ordinary CPU launches
use the process's available cores. The graph case covers changed inputs, strided storage, empty
outputs and failure reporting across stream events. Run G2 on Grace, whole Hopper and both MIG
profiles when Miyabi is available. [Hardware evidence](../../docs/leaderboard-bugs.md#bugs-and-verification)

The fast gate passes. The separate architecture check still flags the recorder's dependency
on private CPU/JIT types, package dependency direction, class count and member order.
Consolidate the native ABI boundary when cleaning up that module and replay G2 on Arm and
x86 after moving it. [Rule findings](../../evidence/bench/leaderboard/cpu-graph-replay/architecture-check.log)

### [~] Retain launch arguments {#async-lifetime}

#### [x] Callback cases {#async-callbacks}

#### [x] Cancellation cases {#async-cancel}

#### [~] Thread and stream cases {#async-threads}

### [~] Runtime and tooling {#done-runtime}

### [~] Free threading {#runtime-threads}
Depends: #num-config-snapshot

### [x] Python support {#runtime-minors}

### [x] Lazy imports {#runtime-lazy}

### [~] Import evidence {#mod-import-evidence .verify}
Depends: #runtime-lazy

### [-] Installation footprint {#mod-install-footprint .verify}

#### [ ] CPU package {#mod-footprint-cpu .verify}
Depends: #release-cpu

#### [ ] CUDA package {#mod-footprint-cuda .verify}
Depends: #release-gpu

#### [ ] Metal package {#mod-footprint-metal .verify}

DEFERRED (owner, 2026-11-06): returns with the Apple GPU backend (Mojo)
Depends: #release-gpu

### [~] Compilation cache identity {#runtime-cache-identity}

### [~] Async cancellation {#error-group-async}
Depends: #async-callbacks #async-cancel #async-threads #error-group-shape #error-group-progress
