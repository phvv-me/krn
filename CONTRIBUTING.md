# Contributing

## Design principles

The reasons behind the rules, in the order they decide a design question (owner, 2026-11-12).

1. **A type states what changes meaning or dispatch; the compiler reads everything else from the arguments.** Element type, rank and the storage kind (dense, packed, block-scaled, sparse) are types, because the operation tables are keyed by them and a mistake there changes the numbers. Layout, alignment, extents and strides are facts of the actual arguments: they enter the specialization key at capture, never the type.
2. **Optional means inferred, assertable and never silent.** With no declaration the compiler adapts to what it is given and says what that cost (a copy with its bytes, an uncoalesced load). A declaration (`Annotated`) is an assertion: a violation is a named error, never a conversion.
3. **One idea, one family.** Quantized, packed and block-scaled data are element formats (`MXFP4`, `NVFP4`), not a second tile class; a sparse layout is a storage class, not a flag on a dense one.
4. **Standard names.** A format or layout takes the name its field uses, as an acronym when there is one: `CSR`, `CSC`, `COO`, `BSR`, `NM`, `MXFP4`. Every standard name stays supported. A token-compact alias of the same object (`mx4`, `mx8`, `nv4`) may sit beside it when it costs fewer tokens and names nothing else (`NF4` is QLoRA's NormalFloat4, so it is never used for NVFP4); the alias is never a second type (owner, 2026-11-12).
5. **Specialize quietly, refuse loudly.** A new layout or shape recompiles without ceremony; a mix that changes numbers (precision), a pattern that does not hold (2:4) or a feature the target lacks raises an error that names the cause and the explicit way out.
6. **Hidden by default, inspectable always.** Tile layouts, swizzles and fragment orders belong to the compiler, as in Triton; `x.layout`, `krn.explain` and the profiler show what it chose, and an expert interface for writing layouts can come later without changing the default.

## Decisions and rules

The short reference for what has been decided, and by whom and when. AGENTS.md carries the detailed wording for agents; a change to a decision edits its line here and in AGENTS.md together.

### Product

1. macOS and Linux only; no Windows branch, table or test (owner, 2026-11-02).
2. No command line and no verbs; cyclopts appears only in the maintenance tools under `krn._internals` (owner, 2026-11-02).
3. No pydantic: value types are `@value`, IR nodes are `@node`, and an ABC subclass with value boilerplate is a `Record` (owner, 2026-11-02 and 2026-11-07).
4. A class is split out only when several places use it, keeping separation of concerns: one `Device`, not DeviceEntry, DeviceRef and DeviceIdentity (owner, 2026-11-07).
5. Code in `krn._internals` is private: users and examples never import it, and nothing in it is re-exported (owner, 2026-11-03).
6. The simplest API: correct behavior is the only path, never a switch or an opt-in flag (owner, standing).
7. The API is `import krn`, `from krn import types as T`, `x = device.empty(T.u32, n)`, then `kernel[device](...)`, or `kernel(...)` when every argument already sits on one device; `device.sync()`, never `synchronize()` (owner, 2026-11-07). Kernels return their outputs rather than taking output buffers: `y = saxpy(a, x)`. Parameter types are optional and inferred from each call's inputs, and explicit types stay allowed. Type parameters (templating) give low-level control over input, output and intermediate types (owner, 2026-11-08). Also decided by the owner, 2026-11-08:
   - The device is optional. krn discovers the device, the target, tile sizes and launch geometry from the call's context, and caches one compiled variation per combination it sees.
   - Tile sizes are launch configuration, never kernel arguments, as in Helion: `matmul(a, b)` picks them, and `matmul[Tiles(16, 16, 8)](a, b)` overrides them.
   - Constants are inferred: every value the compiler can compute at capture is a constant, judged per definition (a reassignment outside a loop stays constant), and a value it cannot (carried by a loop, read from data) is an ordinary variable, never an error where a runtime form exists. An entry int or field is keyed by value only where a constant pays (a range step, a tile extent, a capacity), so sizes do not recompile. Constants are not tunable: tuning goes through launch configuration. `Const[...]` is only an optional pin, and a stored `Const` is refused by name (owner, 2026-11-22 and 2026-11-26).
   - Size is a specialization axis like target and dtype: the compiler plans one thread, one group, one block or several blocks from an extent's size class, keys the class (never the raw size) and names it in `explain()` (owner, 2026-11-26).
   - A variant is `@parent.on(condition)`, and any variant can be refined again, so variants form a graph under one general function: conditions are a vendor (`Apple`, `NV`), an architecture level that means that level or newer (`Apple[9]`, `NV[89]`; an exact level `NV["90a"]`), combined with `|` and `&`; dtypes stay annotations; a variant's unannotated parameters take the parent's; calling the parent by name runs its body; the most specific variant wins, and two that tie are refused at registration (owner, 2026-11-26).
   - Logical and physical: an `items` loop and a tile are logical, and the compiler maps them to a thread, a group, a block or chunks by size class, naming the mapping in `explain()`; explicit indices (`thread.index`, `block.index`, warp and lane code, `krn.lang.<vendor>` calls) are physical and never remapped (owner, 2026-11-26).
   - `@` is the general product: the compiler picks, per device, dtypes and size class, the fastest correct route among a vendor library call (a whole-kernel product, or one whose epilogue the library fuses), a device-side library inside the kernel, and krn's own matrix-unit code (the route when the product is fused with other work); the choice is measured and cached, `explain()` names it, and `.on` can pin it (owner, 2026-11-26).
   - Related kernels are written once as a family kernel in krn's library with their varying parts as function parameters (`normalize_rows`, `mean_of`), and each example launches it with its parts (owner, 2026-11-26).
   - Statistics are a flexible system that retrieves what a kernel asks for (owner, 2026-11-27): a family kernel names the statistics it needs over an axis or a set of axes, and the compiler gathers them in one pass or several, whichever measures faster; one pass is not a rule.
   - Performance comes first and a kernel's size in tokens second (owner, 2026-11-27: "finding ways and patterns to reduce number of tokens is also a priority albeit secondary to performance"): a form that saves tokens but costs speed waits until it is as fast; between equally fast forms the one with fewer tokens wins; each family batch reports both per folder, before and after. With agents writing code, what lasts is the contract (types, numerics, a family's oracle), so the tokens a user writes go to the contract, not to a schedule.
   - Short aliases name common types, for example `vf32` for a float32 vector and `mf16` for a float16 matrix.
   - A call with only NumPy inputs returns device tensors.
   - Elementwise kernels may return a comprehension, `return [f(v) for v in x]`.
   - A SIMT kernel that returns an array infers its launch size from the output.
   - Untyped Python numbers adopt the type they meet at each use. The types say so too: a parameter typed `u1` also accepts a Python bool, an integer type accepts a Python int, and a float type accepts a Python float, so `search(s, i, pattern, False)` type-checks as written (owner, 2026-11-08).
   - Host data enters a struct as explicit tensors, `Column(values=krn.tensor(arr), ...)`; struct fields stay typed as device tensors (owner, 2026-11-08).
   - Every operation is defined in one place, its own function: a generic body in plain krn code, `@native` lowerings, and per-vendor then per-architecture specializations dispatched like `functools.singledispatch`, from simple to complex. No `todo()` stubs and no central compiler tables per operation; the mechanism extends to numerics, types and every kind of function (owner, 2026-11-08; design #op-definitions).
   - f64 on the Apple GPU is refused with an explained error, never emulated (owner, 2026-11-08).
   - A reduction returns the operand's type by default, whatever it accumulates in internally: `Tile[f16].sum()` is `Tile[f16]`, accumulated in f32. `Acc=` changes only the accumulator, `D=` only the result (owner, 2026-11-09; this replaces the dtype=f32 default of numerics Q1).
   - krn supports at least every libdevice function, each with a proper docstring. A `fast` form exists only where the hardware has the instruction; the precise form takes a software fallback where a target lacks it, as on Apple. Hashing and other numerically useful helpers (as in NumPy and SciPy) are welcome where they earn their place (owner, 2026-11-09).
   - The formal math and library semantics (names, result types, precision, fast forms, errors, masked lanes, subnormals, refusals, docstrings) live in roadmap/01-language/math-semantics.md; a change edits both (owner, 2026-11-09).
   - Rounding names: `round` rounds half to even, as Python and NumPy do; `round_away` rounds half away from zero, as C's `round`, libdevice's `__nv_round` and Metal's `round` do (owner, 2026-11-09).
   - Performance first: krn follows the device's own behavior, NVIDIA's where vendors differ, and matches it elsewhere only when that is cheap. Floating point is IEEE (inf and NaN, no NaN checks by default); float-to-integer conversion of a NaN or out-of-range value stays checked (owner, 2026-11-09; math-semantics rules 11 to 14).
   - Metal's tan at 5 ULP on huge arguments is accepted. The benchmark gains a measured-precision metric that reports real ULP per function and target (owner, 2026-11-09).
   - Typing never uses `object` or `Any`; prefer precise types, even if only `Container` or `Sequence` (owner, 2026-11-09).
   - Operations are typed in one file: the `.py` holds each operation's scalar, Tile and Tensor overloads and its real krn body, so there is one signature list. Where a checker gap, not krn's code, blocks a correct function, a targeted ignore is allowed, scoped to the one error code and carrying a FIXME that links the filed upstream issue. It is removed when the checker is fixed. No placeholder bodies: no `todo()` anywhere, and a `raise NotImplementedError` only where a target has no directive for the operation, naming the feature, the target and what to do instead. A declared operation's body is real krn code, or calls `intercepted_by_capture(name)` (capture lowers it at its call) or `native_only(name)` (no host or portable form, only a target lowers it), both from `frontend/declarations.py`; an abstract method is marked `@abstractmethod` with a `...` body (manager, 2026-11-13, applying the owner's follow-the-recommendations ruling to the 191 stubs; owner, 2026-11-13, narrowing the raise to target-specific directives). Bugs found in third-party tools are filed upstream with a minimal reproduction, or an existing issue gets a short comment (owner, 2026-11-09; this replaces the same day's stub-file decision).
   - Type parameters are bound by keyword at the call, `matmul(a, b, Acc=T.f16)`.
   - Kernels accept the names of Python's built-ins (max, min, abs, sum, round and the rest), with the same names in `krn.math` replacing longer ones such as maximum. Short names and acronyms are preferred.
   - Types never say "bool": the one-bit type is `u1`, with aliases such as `vu1`. The alias family covers every width krn supports.
   - One function, `T.info(dtype)`, gives any type's limits on the host and inside kernels: bits, min and max, plus eps, tiny and resolution for floats. It merges torch's finfo and iinfo.
   - Three loops share one grammar, `for idx in name(tensor or extents)`: `items` (one element per thread, rank 1 to 3), `tiles` (one tile per block; it replaces `block.tile`) and `chunks` (an axis walked in order with loads overlapped; it replaces `pipelined`). `range` and `enumerate` work inside kernels wherever they are needed.
   - `x.map(f)` is a chainable method, and elementwise kernels may also return a comprehension.
   - Constructors take the shape first, as NumPy and torch do: empty, zeros, ones, full, eye, arange, linspace, tril and triu, and the *_like forms, the same on devices and inside kernels. Their dtypes are flexible through type parameters.
   - Renames: maximum and minimum become math.max and math.min; reciprocal becomes recip; popcount, leading_zeros, first_set and reverse_bits become popc, clz, ffs and brev; add_sat becomes saturating_add; ceildiv becomes math.cdiv; types live under `T` only.
   - `krn.atomic`, `krn.warp` and `krn.simd` (true packed-lane operations) are portable. Each function lowers to the native instruction where the hardware has one and to software where it does not, refusing by name only what no software route can give, and `explain()` shows which path each call took. Raw vendor intrinsics live in `krn.lang.nv`, `krn.lang.apple` and the other vendor modules and fail by name elsewhere, so there is no top-level `krn.intrinsics`; its portable bit operations join `krn.math`.
   - Kernels may use `math.inf` and `-math.inf`. `round` keeps the float type. Integer narrowing keeps the low bits (math-semantics rule 6), so `.to(T.u1)` keeps the low bit (2 becomes False, and `True + True` wraps to False); write `!= 0` for a nonzero test.
8. NumPy arguments are copied to the device and back automatically (owner, 2026-11-07). A call with host arrays only runs on the default device; a call on device tensors runs where they live; a call mixing tensors of two devices is refused by name (owner, 2026-11-08, replacing the 2026-11-07 refusal of device-less host calls).
9. A backend is an object with `is_available()` and `unavailable_reason()`, never a string (owner, 2026-11-07).
10. `kernel.run_on_all_devices(...)` launches one kernel on every device at once with free threading, not a loop; its two-device proof waits for the CPU and iGPU backends (owner, 2026-11-07 and 2026-11-08).
11. Everything runs on the device, with no speed loss; device bounds checks come at no cost where they are provable (owner, 2026-11-07).
12. Arithmetic follows IEEE 754 and ISO two's complement as the hardware does, performance first (owner, 2026-11-09: "we should keep int unchecked because this kind of slowdown is unnaceptable. If we can make this cheaper, then do it"): no FMA contraction unless the numeric settings allow it; literals keep the tensor dtype under compile-time range checks; integer arithmetic and integer narrowing wrap; float arithmetic gives IEEE inf and NaN; the explicit `checked_*` and `saturating_*` forms raise or clamp, and are kept as cheap as possible. Only an operation whose hardware result is undefined or differs across vendors stays checked (float-to-integer conversion, integer division by zero); see roadmap/01-language/math-semantics.md. Reductions return the operand's dtype with an f32 accumulator for floats of 32 bits or fewer, f64 for f64 and the operand type for integers (owner, 2026-11-09; `Acc=` and `D=` each change only their own type, through checked conversions). The explicit forms keep Rust's names, `checked_*` and `saturating_*`; plain operators wrap, so no `wrapping_*` spelling is needed (owner, 2026-11-09, superseding the checked default of 2026-11-08).
13. Reduction order is a mode of `krn.configure(reproducibility=...)`: `native` (the default) lets each target reorder a reduction for speed, so the CPU may vectorize it; `repeatable` pins the order; `portable` uses one canonical order on every target. A target never reorders beyond what the mode allows (owner, 2026-11-08).
14. A feature a target lacks raises an error naming the feature, the target, why the hardware lacks it and what to do instead; never silently, never as a warning (owner, 2026-11-02). krn generalizes so that most of it runs on any hardware; what is unique to one vendor (the Neural Engine, a vendor's matrix instructions, CUDA graphs, clusters) lives in a module named after the vendor under one parent, `krn.lang.nv`, `krn.lang.apple`, `krn.lang.amd`, `krn.lang.intel`, `krn.lang.qc` and so on, never in the portable core. The vendor key is spelled `nv` everywhere, and `warp` keeps its name, with the warp size as a target detail (owner, 2026-11-08).
15. Profiling has no root switch: a session fills everything that needs no permission, the general profiler warns with FeatureUnavailable or MissingPermission when it cannot reach a feature, and a direct device reading such as a temperature raises (owner, 2026-11-07).
16. Debugging has no switches: a `breakpoint()` in a kernel implies the debug build, line tables are always on, and the device debugger builds on cuda-gdb with Python's attachable debuggers (owner, 2026-11-07).
17. Torch's dispatcher and autograd are reused through optional adapters; krn has no autograd engine of its own and never requires Torch (accepted roadmap contract).

### Backends

18. We never write C, C++, CUDA C, Metal Shading Language, HIP C++ or OpenCL C ourselves, in files or in strings. A tool that generates or compiles C inside itself is fine, so CUDA-Python is free to use in full; vendor C ABIs are called through Python bindings or ctypes (owner, 2026-11-06, clarified 2026-11-08). One exception (owner, 2026-11-19: "it is fine to write C++ if it is just calling a function like __nv_exp2"): a wrapper of one line a function that only calls a vendor header's own function, so that it links into a kernel, held in one file, `src/krn/_internals/cuda/header_link.py`, and reached as `krn.lang.nv.<header>.<function>`.
19. krn's own IR printed to LLVM IR is one route among several; other backends (CUDA-Python, Mojo, MAX and more) are supported too, for flexibility. Rust only if it is really needed (owner, 2026-11-08).
20. A backend may keep its quirks: its expected differences in results (FMA contraction, denormals, fp64, reduction order, transcendental accuracy) and in performance are documented per backend, and krn's own routes stay strict (owner, 2026-11-08).
21. A backend that brings only disadvantages (more dependencies, larger installs, lower speed, correctness issues) is not implemented (owner, 2026-11-08). The backend comparison table shows every cost of each alternative, so the judgement rests on numbers: dependency download and install size, system prerequisites, start-up and first-compile time, per-call overhead, kernel time, memory, lines of code, strictness, platforms and license. krn's backends range from very small to very large, and the table shows which is which (owner, 2026-11-08).
22. Apple comes next and Intel later (owner, 2026-11-08), on every Apple device a route reaches (owner, 2026-11-08): the GPU through AIR (llvmlite, then metal-as and metallib, then PyObjC Metal), the CPU through an llvmlite JIT with Accelerate for libraries, and the NPU (Apple's name for the Neural Engine; owner, 2026-11-13: say NPU) through the private in-memory MIL compiler that PyObjC reaches without signing (2026-11-08).
23. The Apple GPU route requires Xcode and its Metal Toolchain; an Xcode-free route (an LLVM bitcode downgrader plus our own metallib writer) waits as an alternative for when the toolchain causes problems (owner, 2026-11-08).
24. The NPU's purpose is lower power. krn first exposes it in `krn.lang.apple.npu` (rule 14) as an open, experimental surface (its programs, buffers shared with the GPU, events, and precisions beyond fp16 such as int8 and fp8), so calling it from CPU or GPU code and splitting one op across it and the GPU can be tried before any placement policy is fixed (owner, 2026-11-08).
25. Julia is deferred as a backend: `with_julia.jl` stays the benchmark's Julia version on Apple and NVIDIA, and its designs are borrowed where useful. AMD goes through Mojo or hip-python (owner, 2026-11-08).
26. Order of work: krn first works and is correct on every device it supports today (the NVIDIA cards and Apple), in the simplest form, and benchmark v1 compares every language there. Speed comes after, in a profile-and-optimize loop across all systems at once, with caches and launch techniques, while the API stays as simple as possible (owner, 2026-11-08). krn's profiling system gains a general benchmarking module, in the spirit of NVIDIA's nsight-python: a decorator for configuration sweeps, one timing protocol with proper warmup for CUDA, Metal and the CPU, metrics beyond wall-clock time, and structured output to the lake (owner, 2026-11-09).

### Evidence and tests

27. No emulator and no simulator: they give fake results (owner, 2026-11-07).
28. No unit tests. Integration tests (`tests/integration`) are general and hardware-agnostic: each runs the public API on every device `krn.devices()` lists, against an independent reference (NumPy, Python integers or a closed form), and expects no vendor. Vendor-specific behavior is shown by the examples and by the named refusals a target documents, never by a per-vendor expectation in an integration test. Hypothesis properties (`tests/properties`) are a handful, each over a whole input space against an independent oracle. No fakes, no mocks (owner, 2026-11-07; integration rewrite, owner, 2026-11-09).
29. A feature is verified the way a user runs it: the example as a script on each card. Skips and capture-only runs are not evidence (2026-11-07).
30. Examples sit flat in `examples/working/` and `examples/planned/`, named `NNN_group_what.py`, with the groups 0 baseline, 1 language, 2 numerics, 3 diagnostics, 4 threads, 5 tiles, 6 dense, 7 workloads, 8 async, and 9 debugging and profiling (owner, 2026-11-07).
31. The examples are krn's benchmark, and the leaderboard is `tests/bench/`, in this repository with every competitor's code (owner, 2026-11-27); its L1 problems come from KernelBench, which krn does not own, and keep its numbers as their provenance. Each becomes a folder `NNN_group_what/` holding:
    - `common.toml`, constants only;
    - `_numpy.py`, the reference every version is checked against;
    - one version per kernel language: `_krn.py`, `_cuda.py` (cuda.core and numba-cuda), `_cutile.py`, `_cute.py`, `_triton.py`, `_helion.py`, `_tilelang.py`, `_tilus.py`, `_mojo.mojo` and `_julia.jl`;
    - reference versions in array libraries: `_torch.py`, `_jax.py` and `_cupy.py` (CuPy through array operations and `cupy.fuse` only, never C-string kernels);
    - `_numba.py`, Numba on the CPU, for CPU runs. `_cuda.py` moves to numba-cuda-mlir (`from numba_cuda_mlir import cuda`, NVIDIA's MLIR-based Numba) where it works; it is young, so numba-cuda stays the fallback (owner, 2026-11-09).

    Every language feature gets a short example of its own, so each one is tested on the devices and measured by every benchmark metric. The leading underscore keeps a version from shadowing the package it imports. Every version, krn's included, is the shortest correct form, and every version meets the standard under Benchmark examples below (owner, 2026-11-08).
32. Every closing round runs the whole `krn-ci` and the whole hardware suite on each card, never a per-file subset (2026-11-07).
33. A roadmap item closes only after an independent review checks the route its examples take, not only their pass count (2026-11-07).

### Process

34. No commits, tags, pushes or releases without the owner's explicit instruction (owner, standing).
35. Owned runners only; paid jobs, rentals and GPU credits need an owner-approved campaign and cap. crimson's GPU 0 serves AIZK and is never used (owner, standing).
36. Results go to the lake: they are written under `evidence/`, enter the lake through `mb data lake ingest` and leave the tree at once with `mb data lake evict`, and the lake keeps table data only (owner, 2026-11-06 and 2026-11-07). krn has no `tmp` or `scratchpad` folder: scratch lives in the system's temporary directory (owner, 2026-11-29).
37. Findings, decisions and dev logs go to AIZK, not to report files for the owner (owner, 2026-11-08).
38. The roadmap in `roadmap/` owns contracts and state, and only the manager edits it (2026-11-05). What the owner says about krn's plans, state or direction is written there the day it is said, never in an agent's memory (owner, 2026-11-30: "you should not be writing things in memory, delete memory and use the roadmap").
39. Python 3.14 through Mainboard; a newer minor enters only after its lanes pass (standing).
40. Acronyms stay uppercase in class names (`CUDADevice`, `GPU`, `NPU`); brands keep normal capitalization (`Nvidia`, `Apple`) (standing).
41. No print, `typing.Any`, `object` annotations or type ignores; a cast only where a checker cannot follow correct code, with its reason at the site (standing).
42. A behavior change updates README.md, and the site in `../krn.dev` when its pages change. No changelog before 0.1: the roadmap records state and AIZK the dev log (owner, 2026-11-08).
43. Typing is PEP 695 only (owner, 2026-11-11): no Generic, TypeVar, TypeVarTuple, ParamSpec, TypeAlias or typing aliases of builtins; ruff UP and TID251 enforce it.
44. Annotations are read through `annotationlib` (`krn._internals.annotations`), never `typing.get_type_hints`, `__annotations__` or `from __future__ import annotations` (owner, 2026-11-11).
45. Rank is a literal, not a variadic shape: `Tensor[E, R]` and `Tile[E, R]` with `R` bounded to `Literal[0, 1, ..., 8]` (a default of any rank), no `TypeVarTuple`; `Vector[E]`, `Matrix[E]` and the other rank aliases are `type` statements (owner, 2026-11-12, after ty#4984; int literals are invalid type arguments, so ranks are written `L[2]` with `from typing import Literal as L`, the one sanctioned alias of `Literal`, and `Matrix[E] = Tensor[E, L[2]]`). Extents are runtime values; named axes and static extents are optional `Annotated` metadata read at capture.
46. The element type is `Scalar | Format`: packed and block-scaled formats (`MXFP4`, `NVFP4`, `MXFP8`, `Int4`) are element types of the one `Tile` and `Tensor`; there is no `QTile`. Standard names are canonical and compact aliases (`mx4`, `mx8`, `nv4`) are the same objects. Arithmetic on a format is an explicit row or a named refusal, and `dequantize` and `quantize` are explicit (owner, 2026-11-12).
47. Sparse and other compound storage are nominal classes named by their standard acronyms: `CSR`, `CSC`, `COO`, `BSR`, `ELL`, `NM` (N:M structured: 2:4, 1:2 for tf32, 4:8 for int4) and `Jagged`. No `Sparse24`. A sparse type is never a flag on `Tensor`; `prune`, `to_dense` and conversions are explicit (owner, 2026-11-12).
48. Layout is optional and inferred. Its class (axis order, unit stride, alignment, divisibility, broadcast strides) is read from each argument and keyed into the specialization; a declaration with `Annotated` (`RowMajor`, `ColMajor`, `Aligned[N]`, `Axes("m", "k")`) is an assertion checked at launch with a named error, and the compiler never copies silently (owner, 2026-11-12).
49. Mixing is classified by what it changes: layouts mix freely, sparse formats mix where an operation row exists, and precisions never mix silently: an unlike-dtype product needs a row keyed by (A, B, `Acc=`, `D=`) or a named refusal (owner, 2026-11-12; `roadmap/01-language/mixed-inputs.md`).
50. A roadmap item is accepted when 2 or 3 working examples use it and pass correctly, each asserting on the result or the expected refusal (owner, 2026-11-13). Per-item integration tests are not the route to acceptance; the test folders are being reorganized to one sub folder per example. Items about tooling, releases or contracts that no example can use are accepted on their own named evidence.
51. Host tensors are made like torch: top-level `krn.tensor(obj, dtype=None, device=None, copy=None)`, `krn.zeros`, `krn.ones`, `krn.full`, `krn.eye`, `krn.empty`, `krn.arange` and the `*_like` forms, with `dtype` and `device` optional keywords (the default device is `krn.device()`). `krn.tensor` accepts any object implementing the interop protocols (DLPack, `__array_interface__`, `__cuda_array_interface__`, the buffer protocol, sequences and scalars), not only NumPy; `from_numpy`, `from_dlpack` and the device-first factory methods are removed (owner, 2026-11-13).
52. A vendor library is reached as `krn.lang.<vendor>.<library>.<function>` (`krn.lang.nv.cublas`, `krn.lang.nv.cudnn`, `krn.lang.apple.mpsgraph`), as a vendor header's function is (`krn.lang.nv.cuda_fp16`); `krn.lib` holds only general functions. A general host function is one `General` (`krn.lib.general`): its portable body is krn's own kernels, and `@name.on(condition)` adds a body that calls the vendor library and raises `Declined` for arguments the library does not take, so the function lowers to the vendor call where that is the fastest correct body, measured once a problem. No public class carries a tile's sizes: a kernel takes them as plain ints, which the compiler keys as constants where they are extents (owner, 2026-11-29).

## Benchmark examples

The benchmark exists to show that krn is the shortest, simplest and most natural way to write these kernels, at competitive speed and cost (owner, 2026-11-08). It convinces only if every other version is the best one its language allows and krn's losses are published beside its wins, so these rules are fixed before results come in.

1. One problem per example. The suite's `conftest.py` holds the settings every benchmark shares (rule 7). Correctness runs draw shapes, ragged edges, dtypes and edge values from Hypothesis strategies, so every version meets the same generated cases; timing runs use fixed, seeded inputs per configuration, so numbers reproduce (owner, 2026-11-09). `common.toml` fixes the sizes, dtypes, seed and tolerances, `_numpy.py` computes the reference, and every version checks its result against it. The harness reads `common.toml` and passes its values to each version as arguments, so no version carries a TOML reader its language would not otherwise need. Where multiply-add order matters, strictness is reported against both the two-rounding reference and the fused one.
2. A kernel language's version is a kernel written in that language's kernel model (Julia's `@metal` or `@cuda` function, Triton's `@triton.jit`, Mojo's GPU function). An array-programming version, such as broadcasts and library reductions on GPU arrays, is a reference version and sits in the reference group beside NumPy, Torch, JAX and CuPy (owner's question, 2026-11-08: Julia's softmax had been an array version).
3. A version a language cannot express is listed in `common.toml` with the reason (for example, no device printf), and the table shows it as n/a. A version that fails because its language or toolchain lacks an operation on that hardware (a missing op, a backend codegen gap) shows as unsupported, with the error. No cell is silently missing (owner, 2026-11-09).
4. The best version, in this order:
   - the language's own upstream example or tutorial for the same algorithm, adapted only to the common case, with its URL, revision and license recorded in the folder's `common.toml`;
   - otherwise, written from the language's current documentation as the shortest correct idiomatic version;
   - then an independent expert pass per language that tries to make each version shorter, faster and more idiomatic, and its improvements are kept.
   No version is written to lose: no deliberate slowness, and no boilerplate the language does not need.
5. The same tuning budget for every version: autotuners are capped at the same number of configurations or seconds, on the same card, driver and versions, and the chosen configuration is recorded.
6. The metrics are defined once, in the harness, for the kernel alone (found through each language's syntax tree, never through marker comments) and for the whole file with launch and data setup. Every size and complexity measure is taken after a minimizer: comments, docstrings and spare whitespace removed, and the names the code itself defines (functions, parameters, locals) renamed to short canonical names, while library names, keywords and literals stay, so naming style never decides a comparison (owner, 2026-11-08). Raw counts are kept as secondary information.
   - size, the primary metric: the geometric mean of two modern open tokenizers' counts, DeepSeek V4.1 (deepseek-ai/DeepSeek-V4.1-Flash-1017 at revision 1bae0e10) and Kimi K3.1 (moonshotai/Kimi-K3.1-Pro at revision d9e99b07), loaded offline from files kept in the lake. Raw bytes and zstd-compressed bytes confirm it;
   - complexity: Halstead volume and difficulty from the language's Pygments tokens, cyclomatic complexity, and the number of distinct concepts (library names and keywords) a reader must know;
   - lines, as secondary information;
   - the tie bands, fixed now:
     - Size: a ratio within 0.90 to 1.11 is a tie. That is about three times the tokenizers' disagreement and the noise between two writings of one kernel. A win needs the size outside the band, with zstd bytes not reversing it.
     - zstd bytes and Halstead volume: the same 10 percent band.
     - Cyclomatic complexity: within 1 is a tie.
     - Concepts: within 2 is a tie.
     - Halstead difficulty: a 20 percent band, reported but never deciding;
   - speed: warm per-call host time, kernel time from the vendor profiler, copies, and the cold first compile. Every time comes from krn's benchmarking module in `krn.profile` (rule 26). It applies one protocol on every system, after Nsight's recommendations: warmup until the times are stable, repeated runs reported as a median with spread, cache flushes between runs where the hardware allows, synchronized device timers rather than host wall clocks, and throttling guarded by temperature readings. Results never depend on what cluster machines cannot control: clocks are not locked, versions are interleaved in seeded random order so drift hits them alike, drifting runs are rejected, and the observed clock and temperature are recorded as data (owner, 2026-11-09);
   - work: true FLOP and integer-op counts, three ways. First, the useful work of each example as a formula in `common.toml` (2·M·N·K for a GEMM). Second, krn's own count from its compiled program. Third, on NVIDIA, the hardware's instruction counters through Nsight Compute (nsight-python where needed), which cross-check the other two. Achieved TFLOP/s and TOP/s come from the useful work over kernel time, beside the share of the target's peak from `krn.hw`;
   - cost: the cost-table columns of rule 21;
   - correctness and strictness.
7. The benchmark runs on pytest, with no command line, and builds on Mainboard's existing pytest experiment suite (trials, receipts, registered artifacts, the lake and host dispatch) rather than beside it (owner, 2026-11-09):
   - `kbench` (packages/kbench, owner, 2026-11-11) is the benchmark harness every language shares: the timing protocol, the language registry, the pytest plugin and the report, with no krn import, so every competitor environment runs the same protocol. krn's host (`krn.profile.bench.host`) registers with it and supplies krn's device timers, thermal guard and the device clock of its own launches, which stay in `krn.profile.bench` with no Mainboard dependency;
   - the suite (examples by languages by machines) is a set of Mainboard trials that measure through `kbench`. A piece Mainboard lacks is added to Mainboard, never rebuilt in the suite;
   - the simplest design is pytest-benchmark, already in the workspace (owner, 2026-11-09): its `benchmark` fixture and `@pytest.mark.benchmark(...)` mark, its precision-bounded rounds, warmup, statistics, grouping by parameter, saved runs and regression comparison. krn adds only what it lacks for GPUs, through its own extension points: `benchmark.pedantic(fn, setup=...)` for the cache flush and the thermal wait; `benchmark.extra_info` for device kernel times (CUPTI, Metal timestamps), work counts, temperature and observed clocks; and a hook that turns its JSON into lake records. `@pytest.mark.parametrize` gives sweeps and versions, the suite's `conftest.py` shared settings, a seeded test-order shuffle spreads drift across versions, and separate Hypothesis `@given` tests check correctness;
   - Mojo and Julia versions run in-process through their Python integrations (Mojo's Python import of compiled modules, juliacall), so every version is a pytest test;
   - each environment runs its own session (krn's CUDA 13.5 toolchain and torch's 13.2 cannot share one), and the records meet in the lake.
8. The tables are generated from the results in the lake, never typed by hand: one table per machine (RTX 4090, RTX 5080, RTX 3090, M4 Pro), listing only the versions that run there. Each shows every metric per example and per language, a geometric mean per language, and every n/a and failure, and names its driver and versions.

## Working setup

Python dependencies and optional backends live in `pyproject.toml`. Keep optional vendor libraries out of the base install. The parent workspace owns Mainboard environments, native toolchains, hosts and its shared lock; krn has no separate Mainboard manifest or lock.

Python minors are admitted one at a time. A newer minor enters `requires-python`, the classifiers and the CI matrix together, and only after its installation and compatibility lanes pass on macOS and Linux. Until those results exist the range stays `>=3.14,<3.15`.

From the projects workspace:

```sh
mb dep install --env krn
mb run --env krn krn-ci
mb run --env krn krn-test
mb run --env krn krn-hardware
```

Python 3.15 lanes live in `krn/py315/mb.toml`, a self-contained manifest (run from that folder). `mb run krn-fast`, `krn-test` and `krn-hardware` run 3.15 with the GIL; `mb run --env py315t krn-test` and `krn-hardware` run 3.15t, where the GIL must stay off after the test imports. These are not admitted lanes until `requires-python` changes.

Hardware runs require the selected backend and driver. Use explicit `cuda` or `metal` markers to select a vendor. `--require-hardware` fails a hardware campaign that executes no passing device tests; skipped targets remain unverified.

Owned-runner campaigns are dispatched by hand: `gh workflow run hardware.yml -f runner=owned-metal -f revision=<reviewed 40-character SHA>`. The workflow refuses any other revision, reads no secrets and has no paid hosted option before M4. Host items the repository cannot enforce (ephemeral registration, egress allowlist, OS reset, no sudo) are owner-blocked until the owner does them on each runner.

A standalone checkout can use `uv sync --extra dev`, then `uv run pytest -m 'not hardware'`; install `--extra apple` or `--extra nvidia` only for the relevant device lane. GitHub uses this standalone path to catch accidental workspace dependencies.

Keep maintenance code in the private `krn._internals` packages (`spec`, `codegen`, `compat`) and in `src/krn/data/_unicode_codegen.py`, its checks in `tests/`, compiler input fixtures in `tests/kernels/`, and runnable public examples flat under `examples/working/` (planned sketches under `examples/planned/`), named as rule 30 says, each with a `Milestone:` header that is the only link to a milestone. Keep `Needs:` paths current. The installed wheel contains `src/krn`; `src/stubs` supplies development-only types for optional dependencies. Scratch work belongs in ignored `tmp/`, followed by lake ingestion for anything worth retaining.

Four test folders only. `tests/examples` runs every public example on the card, and its device-free row checks each example's header and numbering. `tests/bench` is the leaderboard (decision 31): kbench times it outside the default test paths and loads no conftest above it, so no fixture or guard of the tests reaches a timed version. `tests/integration` holds end-to-end launches whose expected values come from NumPy, Python, a vendor library or a closed form and never from krn itself. `tests/properties` holds a handful of Hypothesis tests with an independent oracle. No unit test of a private module, no printed-text comparison, no fake, no mock, no monkeypatching of krn, no emulator. `mb run --env krn krn-test` checks the layout and the device-free rows on any host; `krn-hardware` runs everything on a card. Python line coverage is not measured: a suite whose tests run on cards has no useful whole-library figure.

Run Mainboard maintainability rules after each feature, then at milestone integration. Reserve every writable file before using safe autofix; run focused behavior checks again when a fix changes code. Keep existing baseline findings and unsupported parser syntax visible through `check`. A clean subset is not a clean repository, and a skipped file is an analysis gap.

```sh
# From the projects workspace; replace the file with this task's reserved path.
mb run --timeout 300 --env krn krn-rules src/krn/hw/peaks.py
mb run --timeout 300 --env krn krn-rules --fix src/krn/hw/peaks.py
```

`krn-rules` is `mb code rules gate --root . --new`. A run takes about 20 s on a quiet machine and several minutes while test suites run beside it, so bound it; exit 124 is the timeout, not the gate. Exit 0 means no finding is new since each file's last check, not that the files are clean. The first check of a project records its findings without reporting them, so exit 0 on that run does not mean clean; a later check reports the findings that are new since the last check, and every finding of a named file the record has not seen. Exit 1 is a new finding or a refusal such as a file that does not exist, told apart by the printed line. The full baseline is `mb run --env krn mb code rules check --root krn/krn.py`. The gate analyzes the whole owner while reporting and fixing only named files; this preserves caller context. Subfolder-only discovery can misclassify externally used code. Use `gate` for acceptance: `check` can report findings with a successful exit. Keep configured exclusions explicit, never add exclusions to obtain green. Grammar gaps require manual review or a parser repair before claiming complete analysis. Whole-owner checks and cross-file fixes belong to one coordinator on a frozen snapshot; do not run competing autofix jobs or `--unsafe` against other workers' files. Read the current [Mainboard rules implementation](https://github.com/phvv-me/mainboard/blob/main/src/mainboard/analysis/engine/lint/verbs.py) before automating flags.

Use `mb data lake ingest <path>` from the projects workspace before removing evidence. Restore old research with `mb data lake materialize krn/krn.py/experiments`; do not commit restored experiments. The site receives sanitized aggregates and plots, never raw traces or per-run samples.

## Codex review

After a task's peer review and before the manager's milestone review, an OpenAI Codex reviewer from another model family reads the task's changes. It uses `gpt-6-astra` at reasoning effort `xhigh` in a read-only sandbox, reports findings and never edits. The builder or peer reviewer fixes each finding; a finding they dispute goes to the manager.

Write the instructions to `/tmp/krn/<task-id>/codex-instructions.md` from the template below, then run from the projects workspace, with the instructions file as the only argument and both streams kept:

```sh
mb run --timeout 1800 --env krn krn-codex-review /tmp/krn/<task-id>/codex-instructions.md > /tmp/krn/<task-id>/codex-review.md 2> /tmp/krn/<task-id>/codex-transcript.txt
```

All three paths are absolute under `/tmp`, so they resolve the same from any directory. stdout is the review, `codex-review.md`. stderr is the banner, which names the model, reasoning effort and sandbox, followed by Codex's commands, `codex-transcript.txt`. The task takes a path, never the instruction text, and feeds the file to Codex on stdin, so nothing in the instructions reaches a shell. It exits 2 without starting Codex when the file does not exist, has no `Files:` line, names no absolute path on that line, or names an absolute path that does not exist; the message names the problem. The task runs `codex exec`, not `codex exec review --uncommitted`, because CLI 0.160.1 refuses a prompt with `--uncommitted`; about ten agents' edits are uncommitted at once, so the instructions name the files.

Template for `codex-instructions.md`. Paths are absolute. A file in the parent workspace repository gets `git -C` on that repository, since the krn repository's diff does not show it. Keep the `Files:` line at the start of its line. Give one line per named check for every file, with `n/a` and the reason when a check does not apply to that file, so that a skipped check is visible.

```text
Task #<task-id> (roadmap file <roadmap path>, section "<heading>"; read it for the contract, never edit it).
Files: <absolute path 1>, only <lines or tables>, its diff shown by git -C <repo> diff -- <file>; <absolute path 2>, only <lines>.
Checks, each one named: (a) <check>; (b) <check>; ...
Review only these files and lines; ignore every other changed file, since several agents edit this tree at once. You may run git diff and read commands; run no command that writes, and do not run mb, pytest or ruff.
For each file, give a checklist with one line per named check, in order: the letter, the command or read that verified it, and its result (pass, fail, not verified, or n/a with the reason). A check you did not run is "not verified", never a pass; a check that does not apply is "n/a" with its reason, never left out.
Then report each finding as path:line, severity (blocker, major, minor or nit) and reason, and say which findings you judge not real and why. Change nothing: no edits, no commits, no reverts.
```

The review stays in `/tmp`; its findings go back to the builder, and its conclusions to AIZK. Codex runs from the pixi global tool (`codex`, 0.160.1) and needs the owner's login in `~/.codex`; an `rmcp` transport error at start is harmless.

## Coordinate work

The roadmap folder `roadmap/` owns feature contracts and their state; only the manager edits it (the manager's private roadmap tool checks, renders and briefs it). The lake retains research, task attempts and evidence; it is not an agent scheduler. Mainboard batches submit execution lists, not dependency graphs, and repeating an ordinary submission can run it again. One coordinator owns assignments, readiness and reservations. Workers never compete to edit a shared queue file.

1. **Retrieve.** Find the task by stable HTML ID, then read its parent contracts and accepted dependency receipts. Dotted numbers are display locations and may change. Retrieve the previous conclusion, failed approaches and minimized reproducer before researching or testing again.
2. **Admit.** Fill the plain-text brief below. Resolve decisions that affect this task, pin its source snapshot and reserve its writable files. Research, guide drafts and independent backend work can proceed without waiting for an entire milestone.
3. **Assign.** Record the worker, unique attempt token, allowed checks and deadline before dispatch. Parallel workers need disjoint writable paths; shared IR definitions, public exports, dependency locks and generated files get one writer. New required paths go back to the coordinator.
4. **Check.** Workers run the small named acceptance slice against an immutable snapshot, or freeze the files the check reads and verify their digest before and after execution. Disjoint writes alone do not protect shared test inputs. The coordinator combines compatible changes and runs affected integration checks once. Full suites and hardware campaigns are coordinator-owned; an equivalent in-flight job is reused by handle.
5. **Accept.** Review the patch and oracle, verify delivered receipts, then accept the attempt and update the roadmap. A zero exit code without required cases or fetched evidence is incomplete. Local integration is allowed; commits and publication still need approval.

Reserve the physical device for correctness and the whole host for timing. Plain krn pytest does not automatically acquire Mainboard's optional trial-session GPU lease. The coordinator checks existing work and serializes these campaigns. Owned runners only until an approved paid campaign exists. Do not change locks or environments beneath active workers.

Use queue states `waiting`, `ready`, `running`, `review`, `accepted`, `blocked`, `superseded`. Keep one active attempt per task and source snapshot. Choose ready work that unblocks dependencies, then work with no file or device conflicts; do not start blocked tasks to keep agents busy. A missed deadline triggers inspection, not automatic reassignment. After a restart, reconcile workers and Mainboard handles before dispatching anything.

Persist submission intent before calling Mainboard and put the attempt token in the job label. If submission succeeds but its response is lost, mark the attempt uncertain and reconcile registry, host and process evidence before retrying. A missing handle does not prove that no job started.

One session does the work since 2026-11-28, and the `krn-round` tool of worker rounds is deleted (owner, 2026-11-29: "you can delete the unused things"). A round of parallel workers, if one returns, follows the five steps above by hand, with its attempts kept in the lake.

## Keep reusable context

When a task uses an upstream tutorial, blog or kernel, attach its krn translation before implementation: public source URL and revision, operation contract, proposed code, tiny input/output, failure cases, target constraints and the corresponding roadmap leaf. Start with the [translated references](examples/TRANSLATIONS.md). Reuse one mathematical body across targets; record changes to schedules separately from changes to semantics. Preserve licenses when copying source. If an example cannot yet be translated, record the missing contract and reason in its lake task packet rather than silently omitting it. Syntax checks and reference arithmetic never count as successful krn compilation or device execution.

Upstream source is recorded where it is used, with its URL, revision and license (a leaderboard version in the `[provenance.<language>]` table of its folder's `common.toml`). Apache-2.0 files with LLVM Exceptions are readable as source. MAX-licensed components are used through their documented integration APIs only, never as input for generating a MAX replacement or reimplementation.

Use `(repository, stable_id)` for every cross-repository edit, reservation, cache key and receipt; `krn.py/example-4-1-build` and `krn.dev/example-4-1-build` are different tasks. Preserve short IDs only within their own HTML document. Legacy unqualified records require repository reconciliation before reuse.

Store immutable attempts outside package repositories at `/tmp/krn/coordination/<repository>/<task-id>/<attempt-id>/`, never under `evidence/` (owner, 2026-11-08); never overwrite an old attempt. The coordinator alone writes a small round index containing task IDs, states, dependency receipt paths, reservations and handles. Its current copy is operational state, so do not evict it while a round is running. Ingest each checkpoint under a new path. Mainboard does not enforce these agent claims; this is a single-coordinator protocol.

Agents receive `brief.txt`, a short context manifest and only the needed source/evidence. They should not load all archived transcripts. The manifest records source HEAD **and dirty source-file hashes**, roadmap digest, dependency receipts, writable paths, lock/compiler identity, numerical policy, required target, time budget and evidence destination. A source SHA alone does not identify uncommitted work.

Copy any task-specific receipt requirements into the brief. A profiler or media-engine claim requires qualification from the selected provider, device and toolchain; a generic implementation task or another vendor's receipt is insufficient. From M3 onward, milestone acceptance also requires the five capstone benchmark receipts, while implementation and guide drafts can proceed independently.

Before implementation, a design reviewer traces one successful input and one failure through each assigned leaf, including its parent contracts. Record reviewed stable IDs, unresolved assumptions, a concrete counterexample and the smallest proposed correction. Structural checks, a task count or a syntax-valid snippet do not establish semantic review. Keep unfinished review packets in the lake queue with their actual blocker; never mark an entire milestone reviewed because one feature was examined.

For composition, include the callback signature, captures, inferred effects and specialization key. For async work, include issue, visibility, final consumer and storage-release points. For a compiler adapter, identify a supported entry point and one deliberate refusal before implementation. If those contracts are missing, block only the affected leaf and continue independent tasks. Real upstream defects need a minimized, sanitized reproducer and duplicate search before filing an issue; local krn gaps remain local tasks.

Example brief template, not dispatchable until the angle-bracket fields are filled:

```text
Implement <repository>/<stable task ID> on <snapshot digest>, preserving <parent contract>.
Change only <paths>; read <source locations> and <verified references>.
For <small input>, return <value/type/shape or numerical invariant>;
for <failure input>, produce <error and completion boundary>.
Reuse <accepted receipts> and avoid <failed approach with reason>.
Run <focused commands> within <time/device budget>, then report <integration checks>.
Apply <safe rules slice> only to <reserved paths>; report baseline findings and parser gaps.
Stop if <scope or contract condition>; write a blocker instead of weakening the goal.
Return <patch, exact results and receipt paths> under <attempt path>.
No commits, publication, paid compute or environment changes are authorized.
```

Reuse requires matching meaning, not just matching filenames:

- **Research:** same question and contract, source URL/content digest, version and applicability; refresh changed APIs, licenses or relevant new research rather than repeat every search.
- **Correctness:** source closure, test case, lock/compiler/runtime, actual device/driver, inputs, layout, dtype, numerical policy and seed; cached acceptance covers only that scope. A coordinator documents why unrelated edits do not invalidate a receipt.
- **Performance:** all correctness identities plus clock, synchronization, cold/warm state, host isolation and sampling protocol; correctness evidence cannot substitute for timing.
- **Failures:** keep reproducer, observed error and rejected hypothesis; retry only after a relevant change or an explicitly recorded transient failure.

Compiler artifacts, test receipts and research notes are different caches. Never execute an untrusted retrieved binary merely because its hash matches.

## Run a hardware round

The owned CUDA hosts take one batch, `krn/krn.py/tests/hardware/cuda.toml`, from the projects workspace: one job per host, each writing `evidence/cuda/<host>.xml` and its measured record under `evidence/cuda`, which the batch fetches back and the lake keeps (krn has no `tmp` folder: evidence goes under `evidence/`, then `mb data lake ingest` and `evict`; scratch goes to the system's temporary directory). Before a round, check each host the batch names with `mb host list <host> --facts`, and drop a host with a blocking finding from the batch, saying why in its comment. A host that still owes runs an outcome is not set up again, since setup would replace the environment those runs wait on. A shared card is included only when `mb host list <host> --gpus` shows it idle. Price the round before any dispatch:

```sh
mb job submit --batch krn/krn.py/tests/hardware/cuda.toml --estimate
mb job submit --batch krn/krn.py/tests/hardware/cuda.toml --yes
mb proc timeout 3600 mb job show <batch id> --wait --timeout 3500
mb data lake ingest krn/krn.py/tmp/cuda
mb data lake evict krn/krn.py/tmp/cuda
```

Run the watch in the background, since a round outlives a tool call. `--set select="cuda and sparse"` narrows the device tests of any feature, and `--only crimson,gold` picks hosts. Run `mb job list` under `mb proc timeout`, since it can hang on a host that stopped answering. miyabi-g is outside the batch while it is unreachable; when it answers, `mb host hold miyabi-g` comes first, and then one more `[[jobs]]` with `queue = "held"` joins the batch.

## Gates

Each line names one gate, its command and where it runs. A change runs the gates of its size and risk, never the full product on every pull request. This is a development workflow contract: applying a gate to a task still needs that task's own hardware and environment receipts.

```text
Pull request: mb run --env krn krn-ci locally; ci.yml on GitHub; no hardware
Integration: krn-test, then krn-hardware -k metal on the Mac, then mb job submit --batch krn/krn.py/tests/hardware/cuda.toml --set select="<feature marker>" on the hosts whose architecture the change affects; a change to a semantic of a target needs every advertised target that has hardware in the batch
Scheduled: none exists; a campaign is dispatched by hand through the batch file with the exact revision recorded in its manifest
Release: mb run --env krn python -m krn._internals.release SCRIPT --out DIR (with --install krn==VERSION for a published version) writes each lane's receipt on the Mac and silo lanes of the release candidate, then mb run --env krn env KRN_RELEASE=1 python -m pytest krn/krn.py/tests/examples/test_clean_install.py judges its rows; krn-ci, krn-hardware on the declared lanes; docs-only changes run krn-test and the site build only
```

## Retrieve and retain

Only data tables enter the lake (owner, 2026-11-08); receipts, reviews and attempts stay in `/tmp`, and conclusions go to AIZK. These commands run from the projects workspace; query before materializing.

```sh
mb data query "SELECT path, sha256, size FROM lake.evidence WHERE path LIKE 'evidence/krn/%' ORDER BY path"
mb data query "SELECT * FROM jobs"
mb data lake materialize <path>
mb data lake ingest <table dir> && mb data lake evict <table dir>
mb data lake check
```

Older material also exists under `evidence/krn-cleanup-r9/`, `evidence/krn-roadmap-r8/` and the retained `krn/krn.py/experiments/` paths. Query those prefixes for historical work; do not rerun an experiment because it is absent from the new coordination prefix.

`mb job list` can settle jobs; use the SQL view for passive inspection. Remote work must declare fetched output paths, retain its job handle and verify collection before releasing resources. Record a missing replica separately from verified primary storage. Do not claim the second copy exists when the drive is unavailable.

## Report a blocker or result

```text
Repository / task / attempt / source digest:
State: blocked | review
Observed: exact failure or checked result, with receipt path and hash
Cause: dependency | decision | contract | implementation | environment
Tried: smallest reproducer and approaches already rejected
Next: one specific action, responsible agent or owner, and condition for resuming
Resources: job handles and file/device reservations still held
Changes: writable files changed; remaining checks and scope not verified
```

The coordinator releases reservations only after reconciling the worker and its jobs. Resume with a new attempt referencing the old one. A block does not authorize a weaker numerical contract, a silent fallback or a paid runner. Public docs receive sanitized examples, plots and aggregates with their provenance; raw logs and per-run samples remain in the lake.
