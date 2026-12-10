# krn compiler route and backends, 2026-11-06, updated 2026-11-08

Updates since the decision:
- 2026-11-07: the emulator and the CPU device are deleted. Nothing runs on an emulator, a fake or a mock; evidence is an example or an integration test on a real device.
- 2026-11-08: the Apple GPU runs through AIR, not Mojo. The same LLVM IR printer takes a per-target dialect (`src/krn/_internals/nvvm/dialect.py`, rows `NVVM` and `AIR`); Xcode's `metal-as` and `metallib` build the metallib and PyObjC Metal launches it. 49 working examples run on the M4 Pro; the rest are refused by name (64-bit floats, cbrt, subnormals, more than 31 buffers, graph replay, device print, compute-sanitizer).
- 2026-11-08: backends are admitted on net value (CONTRIBUTING rule 21): a backend that only adds dependencies, size, slowness or correctness risk is not built, and each admitted backend documents how its results and speed differ.
- 2026-11-08: Apple on every device: GPU (AIR, built), CPU (llvmlite JIT, planned), NPU (Apple's name for the Neural Engine; an experimental surface in `krn.lang.apple.npu` through the private MIL route; the GPU and NPU split matmul is proven at 17.8 TFLOP/s). Julia is deferred and kept as a benchmark baseline. AMD goes through Mojo or hip-python. Tilus is unsupported until it runs on Python 3.14.

Decided with the owner on 2026-11-06, replacing the 2026-11-05 route (own IR rendered to C, CUDA C++, MSL, HIP C++ and OpenCL C). Studies: /tmp/krn/reroute/backends.md (allowed stacks), inventory.md (what changes), patos-port.md (the patos.cuda port); kept in the lake under evidence/krn/reroute.

## Decision

krn never writes or emits C or C++, and that includes the C-family shading and kernel languages (MSL, HIP C++, OpenCL C). Its backends build on these stacks only:
- the cuda-python stack: cuda.core, cuda.bindings, nvmath-python and cuda.compute, plus CuTe DSL as a candidate;
- hip-python with hipify, and FlyDSL;
- Mojo and Modular MAX;
- llvmlite.
Calling a vendor library's C ABI from Python (ctypes, nvmath-python) is allowed, since no C is written.

The frontend, the typed IR and every check stay as they are: capture, bounded loops, checked arithmetic with deferred checks, collective uniformity and error records. Below the checks, a backend takes over. The oracle is an independent reference (NumPy, Python integers, a closed form), never an emulator (2026-11-07).

## Backend contract

`krn.Backend` is an abstract base class on patos's `Registry`. Each backend:
- declares the targets it serves;
- admits or refuses each IR feature with krn's explained errors (setting or feature, target, why, what to do instead);
- lowers the checked kernel, compiles it with a content-addressed artifact cache, and launches it on its runtime.

`krn.configure(backend=name)` selects one through `Backend.find(name)`, scoped like every setting (#backend-scope-snapshot). The default is `Backend.first_available()` over backends imported in a fixed preference order: cuda-python, then Metal, then the CPU backend once it exists. Optional backends register through the `krn.backends` entry-point group. The public API the examples use does not change with the backend.

## The first backend: cuda-python

krn prints its IR as NVVM IR text: LLVM IR with NVVM intrinsics and metadata, which is not C or C++. `cuda.core.Program(code, "nvvm")` compiles it to a cubin, and cuda.core loads and launches it on explicit streams. libNVVM, nvJitLink and ptxas come as pip wheels, so no toolkit is installed.

Owning the printer keeps krn's semantics under krn's control:
- exact integer widths, and `nsw`/`nuw` only where the checks prove them;
- flush-to-zero, FMA contraction and division precision through compile options.

Libraries come from nvmath-python (cuBLAS, cuBLASLt) and cuda.compute.

The runtime is ported from `patos.cuda`, which is deprecated and is deleted after the port:
- streams and events;
- cuda.core buffers with the CUDA Array Interface and DLPack, replacing CuPy;
- graphs;
- the cubin cache.

patos.cuda's numba compile layer is not ported; the NVVM printer replaces it. cutok, patos.cuda's consumer, may break at the deletion and is fixed later. Each frozen paper's reproduction note records the last patos.cuda commit SHA.

Trial B1 held on 2026-11-06 for the RTX 3090 and 4090, with exact results:
- cold compile 6 to 12 ms, a one-constant edit 3 to 6 ms, a cached cubin 0.03 ms;
- the fastest kernels of the four stacks tried.

The route is NVVM to PTX to cubin. libNVVM 13.2.86 takes the typed-pointer dialect, and the modern dialect is being measured on 13.5. The cuTile, CuTe DSL and Triton trials ran in the same report. Triton's TLX was not importable from any installable release, so Triton waits as a tile backend. Trial B1 (#cuda-python-trial) checked:
- that `Program("nvvm")` accepts sm_86 and sm_89, either with `-nvvm-latest` or through PTX at compute_80 and the Linker;
- the compile, edit and cache times;
- the semantic probes.

## Backends

| Backend | Stack | Targets | When |
|---|---|---|---|
| cuda-python | NVVM IR text, cuda.core, nvmath-python | NVIDIA sm_80 and newer: 3090, A5000, 4090, 5080, GB10, GH200 | built; the full suite passes on the 5080, 4090 and 3090 |
| Metal | AIR text from the same printer, metal-as and metallib (Xcode 27.1 Metal Toolchain), PyObjC Metal | Apple GPU (M4 Pro) | built 2026-11-08; 49 examples |
| Apple NPU | MIL compiled by the private `_ANEInMemoryModel`, PyObjC, IOSurface | NPU, fp16 | experimental surface in `krn.lang.apple`, not a general backend |
| cuTile | cuda-tile (CUDA Tile IR, tileiras) | NVIDIA tile-only kernels | the first tile backend (owner, 2026-11-06; trial exact on sm_86 and sm_89) |
| Triton with TLX | triton | tile-only kernels on NVIDIA, later AMD and Intel | waits for an installable release carrying TLX (none in triton 3.7.1 to 3.9.0, 2026-11-06) |
| CuTe DSL | nvidia-cutlass-dsl | NVIDIA tile kernels | trial now (#cuda-python-cute-trial); a backend if the trial holds |
| CPU | llvmlite in-process JIT of the same LLVM IR, Accelerate on Apple | macOS arm64 first, then Linux x86-64 and aarch64 | next backend; no CPU device until it exists; reordering allowed only by a `krn.configure` mode |
| AMD | Mojo, or LLVM IR to COMGR through hip-python; FlyDSL for MFMA tiles | MI and RDNA GPUs | started 2026-12-10 on loki's R9700 (#lane-amd); MI cards when we have access |
| Mojo | Mojo source compiled by Mojo; MAX for graphs | AMD first; Apple GPU no longer (AIR is built) | with AMD; read the MAX license first |
| Julia | Metal.jl and CUDA.jl through juliacall | none as a backend | deferred (owner, 2026-11-08); a benchmark baseline only |
| Intel | SPIR-V written through llvmlite, loaded by Level Zero (ctypes) or dpctl; pyzes for device facts | UHD 770 and other Intel GPUs | started 2026-12-10 on loki's Arc Pro B70 (#lane-intel) |
| TileLang, WGSL/Vulkan, MLIR | their Python stacks | as each allows | later backends, deferred; Vulkan as a fallback |
| Tilus | tilus | NVIDIA | unsupported until a release runs on Python 3.14 |
| numba-cuda-mlir | numba-cuda-mlir 0.6 | NVIDIA | a benchmark version (`_cuda.py`), not a backend |

One LLVM IR printer is the shared core: NVVM for NVIDIA, AIR for Apple GPUs, a host triple for the CPU, AMDGPU for COMGR, and SPIR-V for Intel. Each target adds a table of legal operations and intrinsics, not a new language.

## Removed

The C, CUDA C++ (NVRTC), MSL, HIP C++ and OpenCL C renderers, the C-specific parts of `compiler/emit.py` (structured `do { } while (0)` exits, C operator precedence, typedefs), clang and NVRTC build paths, and the examples and tests that assert C text get no new work. They are deleted now (owner, 2026-11-06). Git history keeps them; the lake keeps no code copies. #cuda-python-retire finishes the rest: the patos.cuda removal and the frozen-paper notes.
