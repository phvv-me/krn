## [~] krn.profile — Common measurement {#profiling}
Gate: Stable launch identities and runtime ownership.
Refs: 106, 107, 109, 119, 120, 39

### [x] Common event model {#profile-events}
Refs: 106, 107, 109, 119, 120, 39, 36

### [~] CUPTI provider {#profile-cuda}
Depends: #profile-events #cuda-python-backend
Refs: 106, 107, 109, 119, 120, 39, 36

### [ ] Metal provider {#profile-metal}

DEFERRED (owner, 2026-11-06): returns with the Apple GPU backend (Mojo)
Depends: #profile-events
Refs: 106, 107, 109, 119, 120, 39, 36

### [ ] AMD provider {#profile-amd}

DEFERRED (owner, 2026-11-06): returns with the AMD backend (hip-python and FlyDSL)
Depends: #profile-events
Refs: 106, 107, 109, 119, 120, 39, 37

### [ ] Intel provider {#profile-intel}

DEFERRED (owner, 2026-11-06): returns with the Intel backend (llvmlite SPIR-V)
Depends: #profile-events
Refs: 106, 107, 109, 119, 120, 39, 38, 55, 36

### [ ] CPU provider {#profile-cpu}

DEFERRED (manager, 2026-11-07): returns with the llvmlite CPU backend; the launch-record pipeline that served the retired C route is removed until then (profile review 1, F6)
Depends: #profile-events
Refs: 106, 107, 109, 119, 120, 39

### [ ] Profiler validation {#profile-overhead}
Depends: #profile-cuda #profile-nsight
Refs: 106, 107, 109, 119, 120, 39

### [~] Profiling cleanup {#done-profile}
Refs: 106, 107, 109, 119, 120, 39

### [ ] Compilation stages {#mod-stage-profile .contract}
Refs: 181, 182

#### [ ] Stage record {#mod-stage-schema .contract}
Depends: #profile-events
Refs: 106, 107, 109, 119, 120, 39, 181, 182

#### [ ] CPU trace {#mod-stage-cpu .verify}
Depends: #profile-events #mod-stage-schema
Refs: 106, 107, 109, 119, 120, 39, 181, 182

#### [ ] Device trace {#mod-stage-gpu .verify}
Depends: #profile-events #mod-stage-schema
Refs: 106, 107, 109, 119, 120, 39, 181, 182

### [~] Nsight Systems and Nsight Compute {#profile-nsight}
Depends: #profile-cuda #debug-lineinfo

### [ ] Measurement without counters {#profile-open}
Depends: #profile-cuda #debug-lineinfo
