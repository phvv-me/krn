## [ ] Compiler adapters {#backend-adapters}
Gate: Each adapter starts incomplete and opt-in; prioritize the CPU and cuda-python backends and measured interoperability value rather than installing every compiler at once.

### [ ] CPU compilation {#backend-adapter-cpu .research}
Depends: #backend-conformance

### [ ] cuda-python {#backend-adapter-cuda .research}
Depends: #backend-conformance

### [ ] CUDA Tile {#backend-adapter-cutile .research}
Depends: #backend-conformance

### [ ] NVVM surface {#backend-adapter-numba-legacy .research}
Depends: #backend-conformance

### [ ] MLIR {#backend-adapter-numba-mlir .research}
Depends: #backend-conformance

### [ ] Triton {#backend-adapter-triton .research}
Depends: #backend-conformance

### [ ] TLX {#backend-adapter-tlx .research}
Depends: #backend-conformance #backend-adapter-triton

### [ ] TileLang {#backend-adapter-tilelang .research}
Depends: #backend-conformance

### [ ] Tilus {#backend-adapter-tilus .research}
Depends: #backend-conformance

### [ ] CuTe DSL {#backend-adapter-cute .research}
Depends: #backend-conformance

### [ ] hip-python {#backend-adapter-hip .research}

DEFERRED (owner, 2026-11-06): returns with the AMD backend (hip-python and FlyDSL)
Depends: #backend-conformance

### [ ] FlyDSL {#backend-adapter-fly .research}

DEFERRED (owner, 2026-11-06): returns with the AMD backend (hip-python and FlyDSL)
Depends: #backend-conformance

### [ ] Apple GPU {#backend-adapter-metal .research}

DEFERRED (owner, 2026-11-06): returns with the Apple GPU backend (Mojo)
Depends: #backend-conformance

### [ ] Mojo {#backend-adapter-mojo .research}
Depends: #backend-conformance

### [ ] WebGPU {#backend-adapter-webgpu .research}
Depends: #backend-conformance

### [ ] Helion {#backend-adapter-helion .research}
Depends: #backend-conformance #bench-backend-roles

### [ ] Optional compilers {#release-compiler-extras .research}
Depends: #release-root-environment

### [ ] Environment combinations {#release-compiler-isolation}
Depends: #release-compiler-extras
