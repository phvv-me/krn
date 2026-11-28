## [~] krn.runtime {#runtime-core}

### [~] Close compiler/runtime reports {#runtime-audit}

Reproduce CPU tile-barrier staleness, struct/import duplication, cooperative launch admission and cache/graph eviction issues. Fix or explain refusal; do not mark a report resolved without a case.

#### [x] Barrier metadata {#runtime-barrier}
Refs: 7, 8

#### [~] Struct capture {#runtime-struct-import}
Refs: 7, 8

#### [~] Cooperative admission {#runtime-cooperative-admission}
Refs: 7, 8

#### [~] Cache eviction {#runtime-eviction}
Refs: 7, 8

### [~] Retain launch arguments {#async-lifetime}
Refs: 11

#### [x] Callback cases {#async-callbacks}
Refs: 11

#### [x] Cancellation cases {#async-cancel}
Refs: 11

#### [~] Thread and stream cases {#async-threads}
Refs: 11

### [~] Runtime and tooling {#done-runtime}
Refs: 7, 8

### [~] Free threading {#runtime-threads}
Depends: #num-config-snapshot
Refs: 101, 102

### [x] Python support {#runtime-minors}
Refs: 7, 8

### [x] Lazy imports {#runtime-lazy}
Refs: 7, 8

### [~] Import evidence {#mod-import-evidence .verify}
Depends: #runtime-lazy
Refs: 179

### [-] Installation footprint {#mod-install-footprint .verify}
Refs: 179, 180

#### [ ] CPU package {#mod-footprint-cpu .verify}
Depends: #release-cpu
Refs: 179, 180

#### [ ] CUDA package {#mod-footprint-cuda .verify}
Depends: #release-gpu
Refs: 179, 180

#### [ ] Metal package {#mod-footprint-metal .verify}

DEFERRED (owner, 2026-11-06): returns with the Apple GPU backend (Mojo)
Depends: #release-gpu
Refs: 179, 180

### [~] Compilation cache identity {#runtime-cache-identity}
Refs: 9

### [~] Async cancellation {#error-group-async}
Depends: #async-callbacks #async-cancel #async-threads #error-group-shape #error-group-progress
Refs: 351, 354
