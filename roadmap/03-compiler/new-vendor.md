## [ ] A new vendor or dialect: what it is made of and what to look for {#vendor-kit .contract}
Depends: #ir-levels #backend-contracts #vendor-modules
Refs: 551, 556, 557, route.md, ir-levels.md, vendor-modules.md, ../15-backends-bindings/hardware.md

**Owner, 2026-11-16: "We need to think how one would implement a new vendor or dialect support in krn, and what kind of apis to look for."** Written from the three vendors krn has (NVIDIA, Apple, the host CPU) and from the target interfaces read for #ir-levels. Nothing here is built.

### What a vendor is today {#vendor-kit-today}
The host CPU is the newest and the smallest: a `CPU` class of facts in `facts/targets.py`, the `HOST` dialect (178 lines of `_internals/nvvm/dialect.py`), `backends/_cpu.py` (325), `runtime/cpu_backend.py` (446) and `_internals/jit.py` (166), about 1,100 lines. NVIDIA is 149 lines of dialect, 791 of backend and 844 of runtime, with `_internals/cuda`; Apple is 287, 557 and 862, with `_internals/air`.
That is the part a vendor should cost. The rest is the problem: its pieces sit in nine places (`facts/targets.py`, `_internals/nvvm/dialect.py`, `backends/_<name>.py` and the `BUILTINS` tuple, `runtime/<name>_backend.py`, `_internals/<name>/`, `hw/`, `lib/lib_<name>.py`, the profile providers, the vendor lists of `runtime/settings.py`), 19 lines in 12 other files still branch on a vendor's identity (5 in `_internals/operation.py`), and the printer lowers and spells in one step, so a new dialect must be taught inside 11,432 lines.

### The kit: six parts, one folder {#vendor-kit-parts .contract}
A vendor is one folder (Proposed: `krn/_internals/vendors/<vendor>/`, with its public vendor-only names in `krn/lang/<vendor>`), and each file holds one class of one abstract base class. Adding a vendor edits nothing outside its folder but one registration line.

| Part | What it states | What it replaces today |
|---|---|---|
| **Target** | Facts only, no code: the lane model and group width, shared bytes, the `Feature` set, storage and product formats, the table of architectures with their minimum. | the class in `facts/targets.py` |
| **Dialect** | The triple and data layout, address spaces, the nodes legal at the last stage, the rows that rewrite planned nodes into them (#ir-legalization), the spelling of each legal node, and a finish step for the module (kernel entry metadata, limits). | the class in `nvvm/dialect.py`, and the lowering now inside the printer |
| **Toolchain** | Text to a loadable program, the options it takes, and what joins the cache key. | `_internals/cuda/core_compiler.py`, `_internals/air/toolchain.py`, `_internals/jit.py` |
| **Runtime** | A device, its memory, a stream, a launch with its arguments and geometry, a sync, and the delivery of the error buffer. | `runtime/<name>_backend.py` and the `launch` of `backends/_<name>.py` |
| **Discovery** | The devices on this machine and the architecture of each. | `hw/` and the device list |
| **Extras** (optional) | Library candidates behind `krn.lib`, counters for the profiler, vendor-only nodes for `krn.lang.<vendor>`. | `lib/lib_<name>.py`, the profile providers |

Three rules.
- **The compiler never asks who the vendor is.** It asks the target for a fact and the dialect for a row. The 19 identity branches go to facts, as the 14 of #routes-plan did.
- **A missing part is a refusal, not a stub.** A vendor with no group collectives declares no such feature, and a kernel that needs one is refused by name with the way out.
- **Accepted by examples.** A vendor is in when `run_on_all_devices` passes the working examples it admits on a device we own and refuses the rest by name (CONTRIBUTING rule 21 decides whether it is worth admitting at all).

### The probe comes before the kit {#vendor-probe}
Trial B1 of 2026-11-06 (NVVM through cuda.core) is the model: one script, no krn code, a day at most, and its answers decide whether the vendor is built.
1. **Text in, program out.** A hand-written saxpy in the IR the vendor takes, compiled from Python with no C written.
2. **A launch.** The program run on a buffer, and the result exact against NumPy.
3. **Three times.** A cold compile, a one-constant edit, and a cached load.
4. **Semantic probes.** Whether a multiply and an add are fused, what happens to subnormals, integer widths and wrapping, a division by zero, `max` and `min` with a NaN, and float to integer conversion out of range.
5. **Cooperation.** A barrier, memory a block shares, one group collective and one atomic, each checked exactly.
6. **The cost.** The install size, the packages and their licenses, and the Python versions with wheels.

### What to look for in a vendor's stack {#vendor-apis}
The first five are required. Each of the others opens a class of kernels, and its absence is a named refusal.

| Need | The question to answer | NVIDIA | Apple | Host CPU |
|---|---|---|---|---|
| 1. An IR entry that is not C | Which IR does its compiler take, in which LLVM generation, with which required metadata? | NVVM IR text, the modern dialect of libNVVM 13.5 | AIR text, typed pointers, a reader of LLVM 15 or older bitcode | LLVM IR for the host triple |
| 2. The compiler from Python | In process or a subprocess, and from a pip or conda package? | in process, `cuda.bindings.nvvm`, then PTX to a cubin | a subprocess: Xcode's `metal-as` and `metallib` | in process, llvmlite |
| 3. The kernel's calling form | How do pointers, scalars and thread coordinates reach the kernel, and what are the limits? | an argument block, `nvvm.annotations`, registers for coordinates | `air.kernel` metadata, at most 31 buffers, coordinates as arguments | a function a loop nest over the grid calls |
| 4. A launch | Load, bind, dispatch on a queue, wait, and learn of completion or failure. | cuda.core streams and events, graphs | a compute encoder on a command buffer | a call |
| 5. Memory | Allocate, copy both ways, share with NumPy and DLPack. | cuda.core buffers, the CUDA array interface, DLPack | unified buffers | host arrays |
| 6. Shared memory and a barrier | Is there memory a block shares, and does the barrier's meaning depend on which threads reach it? | address space 3, `barrier0` | threadgroup memory, `air.wg.barrier`, which must be `convergent` | a stack tile, no barrier |
| 7. Group collectives | Shuffle, vote, reduce, prefix scan across a group of lanes. | warp shuffle, vote, redux | SIMD-group shuffle, ballot, sum, prefix sum | none |
| 8. Atomics | Which operations, widths and scopes, and float minimum and maximum. | scoped, float extrema | no 64-bit | compare and exchange |
| 9. Math | Which functions are native, with what stated error; fast forms; contraction and subnormal control; rounding modes. | libdevice, approximate intrinsics, directed rounding | `air.*` and `air.fast_*`, no float64, subnormals flushed | the host libm |
| 10. Matrix unit and copies | A native product instruction and its formats; an asynchronous copy. | `mma.sync` and later forms, `cp.async` | `simdgroup_matrix` | none yet |
| 11. Errors and debugging | A compile log with positions, a device print, line tables, a sanitizer; what an out-of-range read does. | sticky errors, `vprintf`, compute-sanitizer | out-of-range reads are silent, no print | host exceptions |
| 12. Facts and telemetry | The device's name, architecture, memory and power, without root. | NVML | Metal device and IOKit | archspec, psutil |
| 13. Profiling and disassembly | Counters and timers without root, and a way to read the machine code. | CUPTI, nvdisasm | signposts, no disassembler | host tools |
| 14. Libraries | Vendor BLAS and friends with Python bindings, for `krn.lib`. | nvmath-python, cuda.compute | MPS, Accelerate | none wired |

For AMD the candidates named in route.md are LLVM IR through COMGR with hip-python, or Mojo, with FlyDSL for its matrix instructions. For Intel they are SPIR-V written through llvmlite and loaded by Level Zero. Neither column is filled until a probe has run on hardware.

### Plan {#vendor-kit-plan}
#### [ ] V1. The host CPU in the kit's shape {#vendor-kit-cpu}
Depends: #ir-legalization
**Do.** Move the smallest vendor into one folder of six parts with the abstract base classes cut to what it uses. Behavior preserving. **Check.** The examples pass on `neon` unchanged, and `git grep` finds no `CPU` or `"host"` branch outside the folder and `facts`.

#### [ ] V2. Apple and NVIDIA follow {#vendor-kit-move}
Depends: #vendor-kit-cpu
**Do.** The same move, one vendor a round, the base classes growing only where a second vendor needs it. **Check.** The 19 identity branches are 0, and the examples pass on `apple_m4` and one card.

#### [ ] V3. The probe as a script {#vendor-kit-probe}
**Do.** The six steps of #vendor-probe as one script with a result table, run first against the three vendors we have. **Check.** It reproduces the trial B1 figures on a card and gives the Apple and CPU rows.

#### [ ] V4. A third GPU vendor {#vendor-kit-third}
This is step L6 of #ir-levels, when there is hardware to gate it on: a probe, then a folder, and no edit to capture or the planner.
