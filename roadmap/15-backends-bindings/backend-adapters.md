## [ ] Compiler adapters {#backend-adapters}
Gate: Each adapter starts incomplete and opt-in; prioritize the CPU and cuda-python backends and measured interoperability value rather than installing every compiler at once.

### [ ] CPU compilation {#backend-adapter-cpu .research}
Depends: #backend-conformance
Refs: 404

### [ ] cuda-python {#backend-adapter-cuda .research}
Depends: #backend-conformance
Refs: 41

### [ ] CUDA Tile {#backend-adapter-cutile .research}
Depends: #backend-conformance
Refs: 391, 390

### [ ] NVVM surface {#backend-adapter-numba-legacy .research}
Depends: #backend-conformance
Refs: 392

### [ ] MLIR {#backend-adapter-numba-mlir .research}
Depends: #backend-conformance
Refs: 393

### [ ] Triton {#backend-adapter-triton .research}
Depends: #backend-conformance
Refs: 394, 395

### [ ] TLX {#backend-adapter-tlx .research}
Depends: #backend-conformance #backend-adapter-triton
Refs: 360

### [ ] TileLang {#backend-adapter-tilelang .research}
Depends: #backend-conformance
Refs: 396, 411, 413, 412

### [ ] Tilus {#backend-adapter-tilus .research}
Depends: #backend-conformance
Refs: 397

### [ ] CuTe DSL {#backend-adapter-cute .research}
Depends: #backend-conformance
Refs: 398

### [ ] hip-python {#backend-adapter-hip .research}

DEFERRED (owner, 2026-11-06): returns with the AMD backend (hip-python and FlyDSL)
Depends: #backend-conformance
Refs: 399

### [ ] FlyDSL {#backend-adapter-fly .research}

DEFERRED (owner, 2026-11-06): returns with the AMD backend (hip-python and FlyDSL)
Depends: #backend-conformance
Refs: 52

### [ ] Apple GPU {#backend-adapter-metal .research}

DEFERRED (owner, 2026-11-06): returns with the Apple GPU backend (Mojo)
Depends: #backend-conformance
Refs: 32

### [ ] Mojo {#backend-adapter-mojo .research}
Depends: #backend-conformance
Refs: 179, 409, 410, 418

### [ ] WebGPU {#backend-adapter-webgpu .research}
Depends: #backend-conformance
Refs: 402

### [ ] Helion {#backend-adapter-helion .research}
Depends: #backend-conformance #bench-backend-roles
Refs: 416, 414

### [ ] Optional compilers {#release-compiler-extras .research}
Depends: #release-root-environment
Refs: 207, 415, 410, 416

### [ ] Environment combinations {#release-compiler-isolation}
Depends: #release-compiler-extras
Refs: 207, 415, 414
