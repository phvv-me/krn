## [ ] Compiler adapters {#backend-adapters}
Gate: Each adapter starts incomplete and opt-in; prioritize the CPU and cuda-python backends and measured interoperability value rather than installing every compiler at once.

### [ ] CPU compilation {#backend-adapter-cpu .research}
Depends: #backend-conformance
Refs: 404

Implement a minimal optional adapter for llvmlite CPU lowering on macOS/Linux x86 and Arm with one elementwise fixture, one reduction and one unsupported-feature refusal before extending its capability record.

- Print the checked kernel as LLVM IR for the llvmlite CPU backend, an in-process JIT planned after cuda-python; CPU devices run on the emulator until it exists.
- Pin the actual supported host OS, architecture, Python ABI and upstream release in a capability receipt before dispatch.
- Use x=\[1,2,3] with x+1=\[2,3,4], sum(x)=6, and a deliberately unsupported operation/type request chosen from the adapter contract.
- If no maintainable public entry point exists, return a blocked adapter report with the missing interface and source rather than claiming an implementation.

### [ ] cuda-python {#backend-adapter-cuda .research}
Depends: #backend-conformance
Refs: 41

Implement a minimal optional adapter for NVVM IR text to PTX/cubin through cuda.core with one elementwise fixture, one reduction and one unsupported-feature refusal before extending its capability record.

- Print krn IR as NVVM IR text and compile it with cuda.core (libNVVM with libdevice, then PTX to cubin); take libraries from nvmath-python (cuBLAS and cuBLASLt) and cuda.compute. The intrinsic and cooperative-group surface is the NVVM surface (`llvm.nvvm.*`).
- Pin the actual supported host OS, architecture, Python ABI and upstream release in a capability receipt before dispatch.
- Use x=\[1,2,3] with x+1=\[2,3,4], sum(x)=6, and a deliberately unsupported operation/type request chosen from the adapter contract.
- If no maintainable public entry point exists, return a blocked adapter report with the missing interface and source rather than claiming an implementation.

### [ ] CUDA Tile {#backend-adapter-cutile .research}
Depends: #backend-conformance
Refs: 391, 390

Implement a minimal optional adapter for cuTile or Tile IR lowering with explicit tileiras and architecture requirements with one elementwise fixture, one reduction and one unsupported-feature refusal before extending its capability record.

- Compare emitting cuTile Python against a supported Tile IR entry point, retaining exact tile layout and effect mappings.
- Pin the actual supported host OS, architecture, Python ABI and upstream release in a capability receipt before dispatch.
- Use x=\[1,2,3] with x+1=\[2,3,4], sum(x)=6, and a deliberately unsupported operation/type request chosen from the adapter contract.
- If no maintainable public entry point exists, return a blocked adapter report with the missing interface and source rather than claiming an implementation.

### [ ] NVVM surface {#backend-adapter-numba-legacy .research}
Depends: #backend-conformance
Refs: 392

Implement a minimal optional adapter for the NVVM intrinsic and cooperative-group surface of the cuda-python backend as an optional independently versioned compatibility route with one elementwise fixture, one reduction and one unsupported-feature refusal before extending its capability record.

- Lower to NVVM IR text for the intrinsics and cooperative-group operations the pinned libNVVM and libdevice versions provide, and refuse the rest; do not assume arbitrary krn semantic IR is accepted directly.
- Pin the actual supported host OS, architecture, Python ABI and upstream release in a capability receipt before dispatch.
- Use x=\[1,2,3] with x+1=\[2,3,4], sum(x)=6, and a deliberately unsupported operation/type request chosen from the adapter contract.
- If no maintainable public entry point exists, return a blocked adapter report with the missing interface and source rather than claiming an implementation.

### [ ] MLIR {#backend-adapter-numba-mlir .research}
Depends: #backend-conformance
Refs: 393

Implement a minimal optional adapter for an MLIR-based NVIDIA route with its own supported Python and operation subset with one elementwise fixture, one reduction and one unsupported-feature refusal before extending its capability record.

- Probe public MLIR/compiler entry points independently of the cuda-python route and refuse unsupported operations.
- Pin the actual supported host OS, architecture, Python ABI and upstream release in a capability receipt before dispatch.
- Use x=\[1,2,3] with x+1=\[2,3,4], sum(x)=6, and a deliberately unsupported operation/type request chosen from the adapter contract.
- If no maintainable public entry point exists, return a blocked adapter report with the missing interface and source rather than claiming an implementation.

### [ ] Triton {#backend-adapter-triton .research}
Depends: #backend-conformance
Refs: 394, 395

Implement a minimal optional adapter for upstream CUDA/AMD Triton and separately qualified Intel XPU builds with one elementwise fixture, one reduction and one unsupported-feature refusal before extending its capability record.

- Translate to an admitted Triton/Gluon program or documented compiler boundary and isolate distribution/version-specific APIs.
- Pin the actual supported host OS, architecture, Python ABI and upstream release in a capability receipt before dispatch.
- Use x=\[1,2,3] with x+1=\[2,3,4], sum(x)=6, and a deliberately unsupported operation/type request chosen from the adapter contract.
- If no maintainable public entry point exists, return a blocked adapter report with the missing interface and source rather than claiming an implementation.

### [ ] TLX {#backend-adapter-tlx .research}
Depends: #backend-conformance #backend-adapter-triton
Refs: 360

Implement a minimal optional adapter for Triton extension passes and target-qualified asynchronous operations with one elementwise fixture, one reduction and one unsupported-feature refusal before extending its capability record.

- Extend the qualified Triton adapter with version-matched extension passes and a serial fallback only when no explicit overlap instruction was required.
- Pin the actual supported host OS, architecture, Python ABI and upstream release in a capability receipt before dispatch.
- Use x=\[1,2,3] with x+1=\[2,3,4], sum(x)=6, and a deliberately unsupported operation/type request chosen from the adapter contract.
- If no maintainable public entry point exists, return a blocked adapter report with the missing interface and source rather than claiming an implementation.

### [ ] TileLang {#backend-adapter-tilelang .research}
Depends: #backend-conformance
Refs: 396, 411, 413, 412

Implement a minimal optional adapter for TileLang targets individually including its Metal path and experimental CPU/CuTe routes with one elementwise fixture, one reduction and one unsupported-feature refusal before extending its capability record.

- Translate to TileLang with per-target capability admission; do not assume Metal and CUDA share all tensor operations.
- Pin the actual supported host OS, architecture, Python ABI and upstream release in a capability receipt before dispatch.
- Use x=\[1,2,3] with x+1=\[2,3,4], sum(x)=6, and a deliberately unsupported operation/type request chosen from the adapter contract.
- If no maintainable public entry point exists, return a blocked adapter report with the missing interface and source rather than claiming an implementation.

- Pin target, execution backend and native compiler separately.
- Measure the lowering work needed for krn callbacks, typed methods and checked errors; missing direct Python syntax does not establish that semantic lowering is impossible.

### [ ] Tilus {#backend-adapter-tilus .research}
Depends: #backend-conformance
Refs: 397

Implement a minimal optional adapter for NVIDIA Tilus layouts and low-bit arithmetic with one elementwise fixture, one reduction and one unsupported-feature refusal before extending its capability record.

- Map krn types/layouts to Tilus program constructs and verify supported accumulator types before performance comparison.
- Pin the actual supported host OS, architecture, Python ABI and upstream release in a capability receipt before dispatch.
- Use x=\[1,2,3] with x+1=\[2,3,4], sum(x)=6, and a deliberately unsupported operation/type request chosen from the adapter contract.
- If no maintainable public entry point exists, return a blocked adapter report with the missing interface and source rather than claiming an implementation.

### [ ] CuTe DSL {#backend-adapter-cute .research}
Depends: #backend-conformance
Refs: 398

Implement a minimal optional adapter for CUDA CuTe layout and tiled-MMA lowering with one elementwise fixture, one reduction and one unsupported-feature refusal before extending its capability record.

- Map layouts and compile-time shapes to CuTe DSL with public JIT entry points; keep native helper dependencies visible in cold-start cost.
- Pin the actual supported host OS, architecture, Python ABI and upstream release in a capability receipt before dispatch.
- Use x=\[1,2,3] with x+1=\[2,3,4], sum(x)=6, and a deliberately unsupported operation/type request chosen from the adapter contract.
- If no maintainable public entry point exists, return a blocked adapter report with the missing interface and source rather than claiming an implementation.

### [ ] hip-python {#backend-adapter-hip .research}

DEFERRED (owner, 2026-11-06): returns with the AMD backend (hip-python and FlyDSL)
Depends: #backend-conformance
Refs: 399

Implement a minimal optional adapter for AMD LLVM IR compilation through hip-python and COMGR with one elementwise fixture, one reduction and one unsupported-feature refusal before extending its capability record.

- Print LLVM IR with AMDGPU intrinsics, compile it to a code object through COMGR with hip-python, and load it through the actual AMD runtime context.
- Pin the actual supported host OS, architecture, Python ABI and upstream release in a capability receipt before dispatch.
- Use x=\[1,2,3] with x+1=\[2,3,4], sum(x)=6, and a deliberately unsupported operation/type request chosen from the adapter contract.
- If no maintainable public entry point exists, return a blocked adapter report with the missing interface and source rather than claiming an implementation.

### [ ] FlyDSL {#backend-adapter-fly .research}

DEFERRED (owner, 2026-11-06): returns with the AMD backend (hip-python and FlyDSL)
Depends: #backend-conformance
Refs: 52

Implement a minimal optional adapter for AMD FlyDSL MLIR and supported ROCm targets with one elementwise fixture, one reduction and one unsupported-feature refusal before extending its capability record.

- Probe FlyDSL IR construction and compilation APIs with explicit AMD target and ROCm version.
- Pin the actual supported host OS, architecture, Python ABI and upstream release in a capability receipt before dispatch.
- Use x=\[1,2,3] with x+1=\[2,3,4], sum(x)=6, and a deliberately unsupported operation/type request chosen from the adapter contract.
- If no maintainable public entry point exists, return a blocked adapter report with the missing interface and source rather than claiming an implementation.

(delete)

### [ ] Apple GPU {#backend-adapter-metal .research}

DEFERRED (owner, 2026-11-06): returns with the Apple GPU backend (Mojo)
Depends: #backend-conformance
Refs: 32

Implement a minimal optional adapter for Mojo source compiled for the Apple GPU on Apple Silicon with one elementwise fixture, one reduction and one unsupported-feature refusal before extending its capability record.

- Emit Mojo source for the Apple GPU backend; report unsupported dtypes such as f64 before launch.
- Pin the actual supported host OS, architecture, Python ABI and upstream release in a capability receipt before dispatch.
- Use x=\[1,2,3] with x+1=\[2,3,4], sum(x)=6, and a deliberately unsupported operation/type request chosen from the adapter contract.
- If no maintainable public entry point exists, return a blocked adapter report with the missing interface and source rather than claiming an implementation.

(delete)

### [ ] Mojo {#backend-adapter-mojo .research}
Depends: #backend-conformance
Refs: 179, 409, 410, 418

Implement a minimal optional adapter for Mojo GPU compilation on documented NVIDIA/AMD/Apple targets without equating MAX serving support to kernel support with one elementwise fixture, one reduction and one unsupported-feature refusal before extending its capability record.

- Probe generated Mojo source and public compiler/runtime interfaces; do not depend on undocumented MAX internal IR access.
- Pin the actual supported host OS, architecture, Python ABI and upstream release in a capability receipt before dispatch.
- Use x=\[1,2,3] with x+1=\[2,3,4], sum(x)=6, and a deliberately unsupported operation/type request chosen from the adapter contract.
- If no maintainable public entry point exists, return a blocked adapter report with the missing interface and source rather than claiming an implementation.

- Record the open-source Mojo compiler and any separately licensed MAX components individually.
- Probe Python entry, source mapping, error transport and GPU launch before adopting a standalone Mojo result as krn evidence.

### [ ] WebGPU {#backend-adapter-webgpu .research}
Depends: #backend-conformance
Refs: 402

Implement a minimal optional adapter for WGSL through wgpu with its narrower type and synchronization capabilities with one elementwise fixture, one reduction and one unsupported-feature refusal before extending its capability record.

- Emit WGSL through wgpu and reject unsupported scalar widths, barriers or subgroup requirements.
- Pin the actual supported host OS, architecture, Python ABI and upstream release in a capability receipt before dispatch.
- Use x=\[1,2,3] with x+1=\[2,3,4], sum(x)=6, and a deliberately unsupported operation/type request chosen from the adapter contract.
- If no maintainable public entry point exists, return a blocked adapter report with the missing interface and source rather than claiming an implementation.

### [ ] Helion {#backend-adapter-helion .research}
Depends: #backend-conformance #bench-backend-roles
Refs: 416, 414

Helion is a comparison point, not a backend (manager, 2026-11-06: it is not on the owner's list of allowed stacks, route.md). Run it beside krn in #bench-backend-roles, pinning the downstream compiler and PyTorch requirements and recording its settings, and never lower krn kernels through it.

### [ ] Optional compilers {#release-compiler-extras .research}
Depends: #release-root-environment
Refs: 207, 415, 410, 416

Design optional compiler-mojo and compiler-tilelang extras only after verifying distributable dependencies and supported Python/platform combinations, keeping native drivers, debug tools and reference frameworks separately documented rather than promising that pip installs a GPU driver. Qualify only selected optional adapters; unselected research candidates do not block a release.

### [ ] Environment combinations {#release-compiler-isolation}
Depends: #release-compiler-extras
Refs: 207, 415, 414

Resolve and smoke-test each selected compiler environment plus the intended same-process combination, reporting incompatible native or Python dependencies and using isolated processes only when their transfer and startup costs are measured; extras add dependencies and do not provide isolation.
