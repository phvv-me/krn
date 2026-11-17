## [ ] Attention targets {#attention-targets}
Gate: One public contract can have different schedules; strong numerical guarantees constrain dispatch and are never silently weakened.

### [ ] NVIDIA schedules {#attention-nvidia}
Depends: #serve-backend-admission #attention-fa12
Refs: 311, 323, 324, 280

Compare krn with admitted FlashAttention and FlashInfer paths on each owned NVIDIA architecture while recording the selected backend and exact restrictions.

- Separate RTX 4090 and RTX 5080 cells; study Hopper/SM100 paths without claiming execution until an approved machine is available.

Qualify dense prefill first; add split-decode receipts only after its independent implementation passes, without delaying the dense result.

### [ ] AMD schedules {#attention-amd}

DEFERRED (owner, 2026-11-06): returns with the AMD backend (hip-python and FlyDSL)
Depends: #serve-backend-admission #attention-fa12
Refs: 345, 346

Map krn primitives to admitted AMD attention schedules using AITER MHA and MLA source and qualify CDNA and RDNA independently.

- Capability differences among the AITER implementations are recorded per target, not generalized from the ROCm brand.

Qualify dense prefill first; add split-decode receipts only after its independent implementation passes, without delaying the dense result.

### [ ] Intel schedules {#attention-intel}

DEFERRED (owner, 2026-11-06): returns with the Intel backend (llvmlite SPIR-V)
Depends: #serve-backend-admission #attention-fa12
Refs: 347, 348

Study Intel attention mainloops and validate the actual owned iGPU capabilities before selecting subgroup or matrix instructions.

- A datacenter XPU implementation is a reference, not proof that the silo iGPU supports its tile or matrix path.

### [ ] Metal schedules {#attention-metal}

DEFERRED (owner, 2026-11-06): returns with the Apple GPU backend (Mojo)
Depends: #serve-backend-admission #attention-fa12
Refs: 349, 350

Build blocked and short-query Metal attention from admitted subgroup and matrix primitives using MLX as a measured baseline.

- Qualify M4 Pro directly and include split-reduction scratch, bandwidth and memory-pressure costs.

Qualify dense prefill first; add split-decode receipts only after its independent implementation passes, without delaying the dense result.
