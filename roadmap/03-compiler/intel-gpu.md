## [~] Intel GPU backend {#intel-gpu}

Deferred on 2026-11-06; taken up on 2026-12-10 on loki's Arc Pro B70 (owner: "We should also try to start integrating
the AMD and intel GPUs, probably each needs its own agent to look into that and specialize krn for them"). The work
and its state are Lane F of #lanes-1210 (#lane-intel); the UHD 770 on silo follows on the same backend.
Gate: the Intel UHD 770 on silo runs krn kernels beside silo's CPU and RTX 5080, through one more `Backend` on the patos `Registry`, with no C or C++ written or emitted (route.md).
Files: src/krn/backends/ (one more registered backend), src/krn/facts/targets.py
Depends: #backend-abc #cuda-python-backend #device-cache

### [~] Intel backend {#hw-intel}

Taken up on 2026-12-10 with #intel-gpu (#lane-intel).
Depends: #intel-gpu #device-live-facts
