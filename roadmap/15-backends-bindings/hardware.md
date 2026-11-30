## [ ] Additional hardware {#hardware}
Gate: Admission probes and capability schema exist.

### [ ] AMD execution {#hw-amd}

DEFERRED (owner, 2026-11-06): returns with the AMD backend (hip-python and FlyDSL)

### [ ] Apple generations {#hw-apple}

DEFERRED (owner, 2026-11-06): returns with the Apple GPU backend (Mojo)

### [ ] NVIDIA generations {#hw-nvidia}

### [ ] Shared hardware model {#hw-facts}

### [ ] PyTorch and MLX {#hw-interop}
Depends: #framework-memory

### [ ] Vulkan option {#hw-vulkan}

### [ ] Compiler reuse experiment {#mod-compiler-trial .research}

#### [ ] Bounded proposal {#mod-compiler-proposal .research}
Depends: #arch-contract #mod-stage-schema

#### [ ] Compiler evidence {#mod-compiler-evidence .verify}
Depends: #arch-contract #mod-stage-schema #mod-compiler-proposal

### [ ] Tenstorrent and Qualcomm {#hw-tenstorrent-qualcomm .research}
DEFERRED (owner, 2026-11-11): Apple and NVIDIA come first; other vendors wait for their hardware. Tenstorrent (open TT-Metalium) is not SIMT: Tensix cores run separate reader, compute and writer kernels over circular buffers and a network-on-chip, so a row must be able to lower at tile or kernel level (#backend-tile-rows), not only at scalar level. Qualcomm (Hexagon and Adreno) needs the same study. **Do** (when hardware arrives): study the programming model first, then add the Target, Dialect and Backend through #op-generality, which must need no core edit.
