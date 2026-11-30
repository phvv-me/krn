## [~] krn.profile — Common measurement {#profiling}
Gate: Stable launch identities and runtime ownership.

### [x] Common event model {#profile-events}

### [~] CUPTI provider {#profile-cuda}
Depends: #profile-events #cuda-python-backend

### [ ] Metal provider {#profile-metal}

DEFERRED (owner, 2026-11-06): returns with the Apple GPU backend (Mojo)
Depends: #profile-events

### [ ] AMD provider {#profile-amd}

DEFERRED (owner, 2026-11-06): returns with the AMD backend (hip-python and FlyDSL)
Depends: #profile-events

### [ ] Intel provider {#profile-intel}

DEFERRED (owner, 2026-11-06): returns with the Intel backend (llvmlite SPIR-V)
Depends: #profile-events

### [ ] CPU provider {#profile-cpu}

DEFERRED (manager, 2026-11-07): returns with the llvmlite CPU backend; the launch-record pipeline that served the retired C route is removed until then (profile review 1, F6)
Depends: #profile-events

### [ ] Profiler validation {#profile-overhead}
Depends: #profile-cuda #profile-nsight

### [~] Profiling cleanup {#done-profile}

### [ ] Compilation stages {#mod-stage-profile .contract}

#### [ ] Stage record {#mod-stage-schema .contract}
Depends: #profile-events

#### [ ] CPU trace {#mod-stage-cpu .verify}
Depends: #profile-events #mod-stage-schema

#### [ ] Device trace {#mod-stage-gpu .verify}
Depends: #profile-events #mod-stage-schema

### [~] Nsight Systems and Nsight Compute {#profile-nsight}
Depends: #profile-cuda #debug-lineinfo

### [ ] Measurement without counters {#profile-open}
Depends: #profile-cuda #debug-lineinfo
