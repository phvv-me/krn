## [ ] Additional hardware {#hardware}
Gate: Admission probes and capability schema exist.
Refs: 119

### [ ] AMD execution {#hw-amd}

DEFERRED (owner, 2026-11-06): returns with the AMD backend (hip-python and FlyDSL)
Refs: 242, 119

### [ ] Apple generations {#hw-apple}

DEFERRED (owner, 2026-11-06): returns with the Apple GPU backend (Mojo)
Refs: 32, 33

### [ ] NVIDIA generations {#hw-nvidia}
Refs: 243

### [ ] Shared hardware model {#hw-facts}
Refs: 119, 55, 33

### [ ] PyTorch and MLX {#hw-interop}
Depends: #framework-memory
Refs: 40, 199

### [ ] Vulkan option {#hw-vulkan}
Refs: 255

### [ ] Compiler reuse experiment {#mod-compiler-trial .research}
Refs: 182, 185, 179

#### [ ] Bounded proposal {#mod-compiler-proposal .research}
Depends: #arch-contract #mod-stage-schema
Refs: 119, 182, 185, 179, 105, 242, 32, 243, 40

#### [ ] Compiler evidence {#mod-compiler-evidence .verify}
Depends: #arch-contract #mod-stage-schema #mod-compiler-proposal
Refs: 119, 182, 185, 179, 105, 242, 32, 243, 40

### [ ] Tenstorrent and Qualcomm {#hw-tenstorrent-qualcomm .research}
DEFERRED (owner, 2026-11-11): Apple and NVIDIA come first; other vendors wait for their hardware. Tenstorrent (open TT-Metalium) is not SIMT: Tensix cores run separate reader, compute and writer kernels over circular buffers and a network-on-chip, so a row must be able to lower at tile or kernel level (#backend-tile-rows), not only at scalar level. Qualcomm (Hexagon and Adreno) needs the same study. **Do** (when hardware arrives): study the programming model first, then add the Target, Dialect and Backend through #op-generality, which must need no core edit.
