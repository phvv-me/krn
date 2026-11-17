## [ ] Additional hardware {#hardware}
Gate: Admission probes and capability schema exist.
Refs: 119

### [ ] AMD execution {#hw-amd}

DEFERRED (owner, 2026-11-06): returns with the AMD backend (hip-python and FlyDSL)
Refs: 242, 119

Qualify one admitted AMD architecture for compilation, execution and profiler access, recording software versions and unsupported operations separately.

### [ ] Apple generations {#hw-apple}

DEFERRED (owner, 2026-11-06): returns with the Apple GPU backend (Mojo)
Refs: 32, 33

Qualify matrix, atomic and subnormal behavior against the admitted Apple GPU family and Mojo release without extrapolating to untested families.

### [ ] NVIDIA generations {#hw-nvidia}
Refs: 243

Qualify the selected PTX instructions, conversions and noftz forms on an admitted NVIDIA architecture with recorded toolkit and driver versions.

### [ ] Shared hardware model {#hw-facts}
Refs: 119, 55, 33

Use official bindings and one native loader; distinguish static facts from telemetry, absent from zero, and reported from tested capabilities. Complete shared registries and requirements.

### [ ] PyTorch and MLX {#hw-interop}
Depends: #framework-memory
Refs: 40, 199

Verify DLPack device identity, layout, stream synchronization and producer/deleter lifetime across admitted framework adapters.

### [ ] Vulkan option {#hw-vulkan}
Refs: 255

Prepare a bounded Vulkan backend proposal identifying required compute and memory features, ownership cost and the workload that justifies implementation.

### [ ] Compiler reuse experiment {#mod-compiler-trial .research}
Refs: 182, 185, 179

Use measured compilation costs to propose one optional alternate-compiler experiment while preserving the Python frontend and accepted numerical contract.

#### [ ] Bounded proposal {#mod-compiler-proposal .research}
Depends: #arch-contract #mod-stage-schema
Refs: 119, 182, 185, 179, 105, 242, 32, 243, 40

Choose one existing kernel family and state the IR boundary, maintenance cost, license provenance and measurable reason to compare an alternate compiler with the current cuda-python backend. Mojo is now open source, including the compiler; evaluate the chosen component license and one small IR boundary, not a supposed universally closed compiler.

#### [ ] Compiler evidence {#mod-compiler-evidence .verify}
Depends: #arch-contract #mod-stage-schema #mod-compiler-proposal
Refs: 119, 182, 185, 179, 105, 242, 32, 243, 40

After accepting the bounded proposal, compare correctness, cold and cached compilation, installed dependencies and execution before recommending integration or rejection. Mojo is now open source, including the compiler; evaluate the chosen component license and one small IR boundary, not a supposed universally closed compiler.

### [ ] Tenstorrent and Qualcomm {#hw-tenstorrent-qualcomm .research}
DEFERRED (owner, 2026-11-11): Apple and NVIDIA come first; other vendors wait for their hardware. Tenstorrent (open TT-Metalium) is not SIMT: Tensix cores run separate reader, compute and writer kernels over circular buffers and a network-on-chip, so a row must be able to lower at tile or kernel level (#backend-tile-rows), not only at scalar level. Qualcomm (Hexagon and Adreno) needs the same study. **Do** (when hardware arrives): study the programming model first, then add the Target, Dialect and Backend through #op-generality, which must need no core edit.
