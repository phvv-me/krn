## [ ] Attention targets {#attention-targets}
Gate: One public contract can have different schedules; strong numerical guarantees constrain dispatch and are never silently weakened.

### [ ] NVIDIA schedules {#attention-nvidia}
Depends: #serve-backend-admission #attention-fa12
Refs: 311, 323, 324, 280

### [ ] AMD schedules {#attention-amd}

DEFERRED (owner, 2026-11-06): returns with the AMD backend (hip-python and FlyDSL)
Depends: #serve-backend-admission #attention-fa12
Refs: 345, 346

### [ ] Intel schedules {#attention-intel}

DEFERRED (owner, 2026-11-06): returns with the Intel backend (llvmlite SPIR-V)
Depends: #serve-backend-admission #attention-fa12
Refs: 347, 348

### [ ] Metal schedules {#attention-metal}

DEFERRED (owner, 2026-11-06): returns with the Apple GPU backend (Mojo)
Depends: #serve-backend-admission #attention-fa12
Refs: 349, 350
