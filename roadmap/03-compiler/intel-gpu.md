## [-] Intel GPU backend {#intel-gpu}

DEFERRED (owner, 2026-11-06): returns with the Intel backend (llvmlite SPIR-V)
Gate: the Intel UHD 770 on silo runs krn kernels beside silo's CPU and RTX 5080, through one more `Backend` on the patos `Registry`, with no C or C++ written or emitted (route.md).
Files: src/krn/backends/ (one more registered backend), src/krn/facts/targets.py
Depends: #backend-abc #cuda-python-backend #device-cache
Refs: 105, 106, 107, 55

### [-] Intel backend {#hw-intel}

DEFERRED (owner, 2026-11-06): returns with the Intel backend (llvmlite SPIR-V)
Depends: #intel-gpu #device-live-facts
Refs: 105, 254
