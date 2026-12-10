# Contributing

## What we must do

The rules below are numbered and dated; this list says which ones a change meets, in the order a change meets them.

1. **Write the shortest correct kernel.** Parameters need no annotation, conversions and constants are the compiler's, a tile's sizes are plain int arguments, and `items(x)` covers every axis (rules 7, 52 and 53). Performance comes first and tokens second.
2. **Keep the public surface small.** One way to do a thing, no switch or opt-in flag, private code in `krn._internals`, vendor code under `krn.lang.<vendor>` (rules 5, 6, 14 and 52).
3. **Run everywhere or refuse by name.** What a target lacks raises an error that names the feature, the target, why, and what to do instead (rule 14).
4. **Prove it on the devices.** Evidence is a working example, an integration test against an independent reference, or a property over a whole input space, run on every device krn lists; no unit tests, mocks or emulators (rules 27 to 29).
5. **Trust only BEST for the leaderboard.** A speed claim needs a replicated campaign over several devices, number types and size classes, fitted by BEST (rule 54).
6. **Keep results in the lake.** Evidence is written under `evidence/`, ingested and evicted; nothing lands in `/tmp` or the tree for good (rule 36).
7. **Record decisions where they belong.** The owner's statements about plans go to the roadmap the day they are said, findings to AIZK, a changed decision to its line here and in AGENTS.md (rules 37 and 38).
8. **Ask before publishing.** No commit, tag, push or release without the owner's explicit word, and no paid compute without an approved campaign (rules 34 and 35).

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
7. The API is `import krn`, `from krn import types as T`, `x = device.empty(T.u32, n)`, then `kernel(...)`, which runs where its tensors live and runs host arrays on the current device (`krn.device()`, or `with device:`); a call names no device (owner, 2026-12-01: "We don't need to pass device to kernel. That is decided based on the inputs"); `device.sync()`, never `synchronize()` (owner, 2026-11-07). Kernels return their outputs rather than taking output buffers: `y = saxpy(a, x)`. Parameter types are optional and inferred from each call's inputs, and explicit types stay allowed. Type parameters (templating) give low-level control over input, output and intermediate types (owner, 2026-11-08). Also decided by the owner, 2026-11-08:
   - The device is optional. krn discovers the device, the target, tile sizes and launch geometry from the call's context, and caches one compiled variation per combination it sees.
   - Tile sizes are launch configuration, as in Helion: `matmul(a, b)` picks them, and ints in the call's brackets override them, `matmul[16, 16, 8](a, b)`, filling the kernel's int parameters that have defaults in their order (owner, 2026-12-01: "can't we just pass them inside brackets as python int and slices"). Brackets take nothing else but a launch geometry: no device and no struct, and a tuple or a slice of sizes waits for autotuning (roadmap launch-forms).
   - Constants are inferred: every value the compiler can compute at capture is a constant, judged per definition (a reassignment outside a loop stays constant), and a value it cannot (carried by a loop, read from data) is an ordinary variable, never an error where a runtime form exists. An entry int or field is keyed by value only where a constant pays (a range step, a tile extent, a capacity), so sizes do not recompile. Constants are not tunable: tuning goes through launch configuration. `Const` is not written: constness is the compiler's call alone, and the IL keeps it as an internal fact (owner, 2026-12-01: "If we leave so many options like, oh, this should be a const or this should be a cast and etc., we are thinking that we understand, but it creates a lot of degrees of freedom") (owner, 2026-11-22 and 2026-11-26).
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
   - A loop over every axis of a tensor is `items(x)`, never `items(x.shape[0], ...)` (owner, 2026-12-01: "enforce items(x) instead of having to pass shape so many times"); `tests/conftest.py` refuses the long form and `python -m krn._internals.shortest --write` rewrites it.
   - Untyped Python numbers adopt the type they meet at each use. The types say so too: a parameter typed `u1` also accepts a Python bool, an integer type accepts a Python int, and a float type accepts a Python float, so `search(s, i, pattern, False)` type-checks as written (owner, 2026-11-08).
   - Host data enters a struct as explicit tensors, `Column(values=krn.tensor(arr), ...)`; struct fields stay typed as device tensors (owner, 2026-11-08).
   - Every operation is defined in one place, its own function: a generic body in plain krn code, `@native` lowerings, and per-vendor then per-architecture specializations dispatched like `functools.singledispatch`, from simple to complex. No `todo()` stubs and no central compiler tables per operation; the mechanism extends to numerics, types and every kind of function (owner, 2026-11-08; design #op-definitions).
   - f64 on the Apple GPU is refused with an explained error, never emulated (owner, 2026-11-08).
   - A type under 8 bits that a target can only emulate is refused with an explained error, never decoded into a wider type: the 4-bit and 6-bit float codes, packed `f4e2m1x2`, and the block-scaled formats built on them (NVFP4, MXFP4) run on the target's own instruction (sm_120a, sm_121a) or raise: a conversion or an operation in a kernel, a block-scaled product, a host product of such tensors, a scaled operand, a quantizer or dequantizer, a packed tensor and a board row. 8-bit codes (MXFP8) and half keep the warning of 11-18 (owner, 2026-12-10: "nvfp4 should never been enabled on mac... it should just raise an error, we had already decided that emulated types under 8 bits raise error").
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
    - `common.py`, the reference every version is checked against, and `_numpy.py`, NumPy's version;
    - one version per kernel language: `_krn.py`, `_cuda.py` (cuda.core and Numba-CUDA-MLIR), `_cutile.py`, `_cute.py`, `_triton.py`, `_helion.py`, `_tilelang.py`, `_tilus.py`, `_mojo.mojo` and `_julia.jl`;
    - reference versions in array libraries: `_torch.py`, `_jax.py` and `_cupy.py` (CuPy through array operations and `cupy.fuse` only, never C-string kernels);
    - `_numba.py`, Numba on the CPU, for CPU runs. `_cuda.py` is Numba-CUDA-MLIR alone (`from numba_cuda_mlir import cuda`, NVIDIA's MLIR-based Numba): numba-cuda is in maintenance mode with no Python 3.15 (NVIDIA/numba-cuda#902), and krn carries none of it (owner, 2026-11-30: "remove numbacuda entirely from the KRN project").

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
40. Acronyms stay uppercase in class names (`CUDADevice`, `GPU`, `NPU`); vendors are `nv`, `apple`, `amd` and `intel` in identifiers and `NV`, `Apple`, `AMD` and `Intel` as class names, and "NVIDIA" appears only in prose (owner, 2026-11-09).
41. No print, `typing.Any`, `object` annotations or type ignores; a cast only where a checker cannot follow correct code, with its reason at the site (standing).
42. A behavior change updates README.md, and the site in `../krn.dev` when its pages change. No changelog before 0.1: the roadmap records state and AIZK the dev log (owner, 2026-11-08).
43. Typing is PEP 695 only (owner, 2026-11-11): no Generic, TypeVar, TypeVarTuple, ParamSpec, TypeAlias or typing aliases of builtins; ruff UP and TID251 enforce it.
44. Annotations are read through `annotationlib` (`krn._internals.annotations`), never `typing.get_type_hints`, `__annotations__` or `from __future__ import annotations` (owner, 2026-11-11).
45. Rank is a literal, not a variadic shape: `Tensor[E, R]` and `Tile[E, R]` with `R` bounded to `Literal[0, 1, ..., 8]` (a default of any rank), no `TypeVarTuple`; `Vector[E]`, `Matrix[E]` and the other rank aliases are `type` statements (owner, 2026-11-12, after ty#4984; int literals are invalid type arguments, so ranks are written `L[2]` with `from typing import Literal as L`, the one sanctioned alias of `Literal`, and `Matrix[E] = Tensor[E, L[2]]`). Extents are runtime values; named axes and static extents are optional `Annotated` metadata read at capture.
46. The element type is `Scalar | Format`: packed and block-scaled formats (`MXFP4`, `NVFP4`, `MXFP8`, `Int4`) are element types of the one `Tile` and `Tensor`; there is no `QTile`. Standard names are canonical and compact aliases (`mx4`, `mx8`, `nv4`) are the same objects. Arithmetic on a format is an explicit row or a named refusal, and `dequantize` and `quantize` are explicit (owner, 2026-11-12).
47. Sparse and other compound storage are nominal classes named by their standard acronyms: `CSR`, `CSC`, `COO`, `BSR`, `ELL`, `NM` (N:M structured: 2:4, 1:2 for tf32, 4:8 for int4) and `Jagged`. No `Sparse24`. A sparse type is never a flag on `Tensor`; `prune`, `to_dense` and conversions are explicit (owner, 2026-11-12).
48. Layout is optional and inferred. Its class (axis order, unit stride, alignment, divisibility, broadcast strides) is read from each argument and keyed into the specialization; a declaration with `Annotated` (`RowMajor`, `ColMajor`, `Aligned[N]`, `Axes("m", "k")`) is an assertion checked at launch with a named error, and the compiler never copies silently (owner, 2026-11-12).
49. Mixing is classified by what it changes: layouts mix freely, sparse formats mix where an operation row exists, and precisions never mix silently in a product: an unlike-dtype product needs a row keyed by (A, B, `Acc=`, `D=`) or a named refusal (owner, 2026-11-12; `roadmap/01-language/mixed-inputs.md`). Scalar and elementwise operands join by rule 53.
50. A roadmap item is accepted when 2 or 3 working examples use it and pass correctly, each asserting on the result or the expected refusal (owner, 2026-11-13). Per-item integration tests are not the route to acceptance; the test folders are being reorganized to one sub folder per example. Items about tooling, releases or contracts that no example can use are accepted on their own named evidence.
51. Host tensors are made like torch: top-level `krn.tensor(obj, dtype=None, device=None, copy=None)`, `krn.zeros`, `krn.ones`, `krn.full`, `krn.eye`, `krn.empty`, `krn.arange` and the `*_like` forms, with `dtype` and `device` optional keywords (the default device is `krn.device()`). `krn.tensor` accepts any object implementing the interop protocols (DLPack, `__array_interface__`, `__cuda_array_interface__`, the buffer protocol, sequences and scalars), not only NumPy; `from_numpy`, `from_dlpack` and the device-first factory methods are removed (owner, 2026-11-13).
52. A vendor library is reached as `krn.lang.<vendor>.<library>.<function>` (`krn.lang.nv.cublas`, `krn.lang.nv.cudnn`, `krn.lang.apple.mpsgraph`), as a vendor header's function is (`krn.lang.nv.cuda_fp16`); `krn.lib` holds only general functions. A general host function is one `General` (`krn.lib.general`): its portable body is krn's own kernels, and `@name.on(condition)` adds a body that calls the vendor library and raises `Declined` for arguments the library does not take, so the function lowers to the vendor call where that is the fastest correct body, measured once a problem. No public class carries a tile's sizes: a kernel takes them as plain ints with defaults, which the compiler keys as constants where they are extents, and a call overrides them with ints in its brackets (owner, 2026-11-29 and 2026-12-01).
53. Conversions are inferred (owner, 2026-11-27: "too many manual castings"; 2026-12-01: "we should not be opening ourselves to mistakes when the compiler is the one that knows how to do it best"). The compiler writes every conversion that loses no value: a literal adopts the type it meets and a literal local widens until its type holds it, two integers of one signedness or two floats where one holds the other join in the wider, and an operand takes the integer type its enclosing operation, variable, destination or parameter expects. A conversion that can change a value (narrowing, int and float, signedness) stays written, and the compiler refuses its absence with an error that names it. A kernel names a type only where the type is its meaning and nothing else in the code determines it: a parameter's domain (`fmix(x: u32 | u64)`), a requested width (`load(data, at, u64)`), the zero or all ones of a requested type (`kind(0)`); `Const` is not written.
54. A leaderboard result is a BEST result, and nothing else is (owner, 2026-12-01: "We also need to be careful with the leader board results and only trust BEST results on several devices, dtypes and input sizes - only this can guarantee validity"). BEST is `kbench.report.best`: a hierarchical Bayesian fit of a campaign's rows, every version timed in at least two replicate processes, on several devices, number types and size classes fitted together. A cell is krn's win only when the 95% interval of its speedup lies above the 1% region of practical equivalence; equivalent, undecided and slower cells are published beside the wins, and the A/A calibration and a second campaign's replication check the fit. One session's medians, one device, one number type or one size class is a measurement that may direct work, never a result that is quoted.
55. An asynchronous function starts with `a` (owner, 2026-12-02: "The rename was to start async functions with 'a' like acopy"): `krn.acopy`, `nv.acopy`, `amemcpy`, `krn.asyncio.adrain`, `krn.asyncio.awindow` and `Latest.aget`; the name of the instruction it emits, such as `cp.async`, stays inside the compiler.
56. krn is SIMT first (owner, 2026-12-08: "I am wondering if we should make krn a simt only library", settled as "ok, we can follow your recommendation"). The GPUs are the places krn is tuned for and the leaderboard's share counts. A CPU place is the reference device: it stays compiling and correct, runs the integration tests, replay and `breakpoint()`, and its leaderboard rows are still written and read apart from the share. It is no longer tuned: no vendor BLAS route, no repeat-launch path under its launch floor and no calibration of its fan-out; a wrong result or a plain defect there is still a bug to fix.

## Benchmark examples

The benchmark exists to show that krn is the shortest, simplest and most natural way to write these kernels, at competitive speed and cost (owner, 2026-11-08). It convinces only if every other version is the best one its language allows and krn's losses are published beside its wins, so these rules are fixed before results come in.

Leaderboard pages belong to operations. Each case identifies its input rank, reduction axes, size recipe and applicable formats. Systems group their measured execution targets. Seven formats and seven sizes are the ordinary numerical sweep; fixed-format cases declare their real dtype and legal input space. Use the existing `@setup` and pytest fixtures. Declare the scalable axes and legal input distributions once in the problem manifest. Record an over-budget shape, missing implementation, or checked numerical failure with its reason. Each measured target and MIG profile keeps its own results under its system.

1. One problem per example. The suite's `conftest.py` holds the settings every benchmark shares (rule 7). Correctness runs draw shapes, ragged edges, dtypes and edge values from Hypothesis strategies, so every version meets the same generated cases; timing runs use fixed, seeded inputs per configuration, so numbers reproduce (owner, 2026-11-09). `common.toml` fixes the sizes, dtypes, seed and tolerances, `common.py` computes the reference, and every version checks its result against it. The harness reads `common.toml` and passes its values to each version as arguments, so no version carries a TOML reader its language would not otherwise need. Where multiply-add order matters, strictness is reported against both the two-rounding reference and the fused one.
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
   - From the projects workspace run `mb run pytest krn/krn.py/tests/bench/<folder>` once per folder. For a named environment, put `--env <name>` before `pytest`. Pass selection and evidence options directly to pytest.
   - `kbench` (packages/kbench, owner, 2026-11-11) is the benchmark harness every language shares: the timing protocol, the language registry, the pytest plugin and the report, with no krn import, so every competitor environment runs the same protocol. krn's host (`krn.profile.bench.host`) registers with it and supplies krn's device timers, thermal guard and the device clock of its own launches, which stay in `krn.profile.bench` with no Mainboard dependency;
   - the suite (examples by languages by machines) is a set of Mainboard trials that measure through `kbench`. A piece Mainboard lacks is added to Mainboard, never rebuilt in the suite;
   - the simplest design is pytest-benchmark, already in the workspace (owner, 2026-11-09): its `benchmark` fixture and `@pytest.mark.benchmark(...)` mark, its precision-bounded rounds, warmup, statistics, grouping by parameter, saved runs and regression comparison. krn adds only what it lacks for GPUs, through its own extension points: `benchmark.pedantic(fn, setup=...)` for the cache flush and the thermal wait; `benchmark.extra_info` for device kernel times (CUPTI, Metal timestamps), work counts, temperature and observed clocks; and a hook that turns its JSON into lake records. `@pytest.mark.parametrize` gives sweeps and versions, the suite's `conftest.py` shared settings, a seeded test-order shuffle spreads drift across versions, and separate Hypothesis `@given` tests check correctness;
   - Mojo and Julia versions run in-process through their Python integrations (Mojo's Python import of compiled modules, juliacall), so every version is a pytest test;
   - each environment runs its own session (krn's CUDA 13.5 toolchain and torch's 13.2 cannot share one), and the records meet in the lake.
8. The tables are generated from the results in the lake, never typed by hand: one table per machine (RTX 4090, RTX 5080, M4 Pro, GH200), listing only the versions that run there. Each shows every metric per example and per language, a geometric mean per language, and every n/a and failure, and names its driver and versions.
9. Only BEST decides a cell (rule 54). A campaign times every version in at least two replicate processes on each machine, over the folder's number types and size classes; BEST fits all cells at once, `--select` picks each side's best version in one campaign and estimates the speedup in another, and a cell's verdict is `faster`, `equivalent`, `undecided` or `slower`. The tables and every claim of a win quote these verdicts. A single session's numbers are a check that a version runs and roughly how fast; they never enter a table as a result.

## Working setup

Python dependencies and optional backends live in `pyproject.toml`; optional vendor libraries stay out of the base install. The parent workspace owns Mainboard environments, native toolchains, hosts and the shared lock; krn has no Mainboard manifest or lock of its own. Python minors are admitted one at a time (rule 39): a newer minor enters `requires-python`, the classifiers and the CI matrix together, after its lanes pass on macOS and Linux. The Python 3.15 lanes live in `krn/py315/mb.toml` and are not admitted yet.

Every command runs from the projects workspace through Mainboard, bounded by a timeout:

```sh
mb dep install --env krn
mb run --timeout 900 --env krn krn-fast       # ruff, format, the device-free tests, pyrefly and ty; also the commit hook
mb run --env krn krn-ci
mb run --env krn krn-hardware                 # every test on this machine's devices
```

Code lives where its kind belongs: maintenance tools in the private `krn._internals` packages and `src/krn/data/_unicode_codegen.py`, compiler input fixtures in `tests/kernels/`, runnable public examples flat under `examples/working/` (sketches under `examples/planned/`, named as rule 30 says, each with a `Milestone:` header and current `Needs:` paths). The installed wheel contains `src/krn`; `src/stubs` supplies development-only types for optional dependencies.

There are four test folders. `tests/examples` runs every public example on the device, and its device-free row checks each example's header and numbering. `tests/bench` is the leaderboard (rule 31): kbench times it outside the default test paths and loads no conftest above it. `tests/integration` holds end-to-end launches whose expected values come from NumPy, Python, a vendor library or a closed form, never from krn itself. `tests/properties` holds a handful of Hypothesis tests with an independent oracle. No unit test of a private module, no printed-text comparison, no fake, no mock, no monkeypatching of krn, no emulator (rules 27 and 28).

## Gates

A change runs the gates of its size and risk:

```text
Every edit:        mb run --timeout 900 --env krn krn-fast
A shared path:     the whole device suite on the Mac before a commit (the capture, the IL passes, the launch path)
A target semantic: the hardware batch on every host whose architecture the change affects
Release:           krn-ci, krn-hardware on the declared lanes, and the clean-install rows of tests/examples/test_clean_install.py
```

Mainboard's maintainability rules run after each feature on the files it touched; a finding the change introduced is fixed before the change is done, and a finding that was there before stays visible:

```sh
mb run --timeout 300 --env krn krn-rules src/krn/<file>.py
```

`krn-rules` is `mb code rules gate --root . --new`. Exit 0 means no finding is new since each file's last check, not that the file is clean; exit 124 is the timeout. Never add exclusions to obtain green.

## Run on the devices

The Mac runs its device tests from a frozen full copy of the tree, so edits during a run cannot reach it. The owned CUDA hosts take one batch, `tests/hardware/cuda.toml`, one job per host; check each host with `mb host list <host> --facts` first, include a shared card only when `--gpus` shows it idle, and price the round before dispatching it:

```sh
mb job submit --batch krn/krn.py/tests/hardware/cuda.toml --estimate
mb job submit --batch krn/krn.py/tests/hardware/cuda.toml --yes
mb proc timeout 3600 mb job show <batch id> --wait --timeout 3500
```

Run the watch in the background, since a round outlives a tool call. No device test runs on a host while its leaderboard session measures. Results land under `evidence/`, then `mb data lake ingest` and `mb data lake evict` on the same path (rule 36); scratch goes to the system's temporary directory.

## Upstream sources and review

Upstream source is recorded where it is used, with its URL, revision and license (a leaderboard version in the `[provenance.<language>]` table of its folder's `common.toml`). Apache-2.0 files with LLVM Exceptions are readable as source; MAX-licensed components are used through their documented integration APIs only. Syntax checks and reference arithmetic never count as successful krn compilation or device execution. A bug in a third-party tool is filed upstream with a minimal reproduction, or an existing issue gets a short comment, before any workaround.

A roadmap item closes after an independent review (rule 33). The Codex reviewer from another model family reads the changed files read-only and reports findings; the builder fixes each one, and a disputed finding goes to the owner:

```sh
mb run --timeout 1800 --env krn krn-codex-review /tmp/krn/<task>/codex-instructions.md > /tmp/krn/<task>/codex-review.md 2> /tmp/krn/<task>/codex-transcript.txt
```

The instructions file names the absolute paths on a `Files:` line and one check per letter; the review stays in `/tmp`, and its conclusions go to AIZK.

## Retrieve and retain

Only data tables enter the lake (rule 36); conclusions go to AIZK (rule 37). Query before materializing:

```sh
mb data query "SELECT path, sha256, size FROM lake.evidence WHERE path LIKE 'krn/krn.py/evidence/%' ORDER BY path"
mb data lake materialize <path>
mb data lake ingest <table dir> && mb data lake evict <table dir>
mb data lake check
```

Remote work declares its fetched output paths, keeps its job handle and verifies collection before releasing resources. Older material sits under `evidence/krn-cleanup-r9/`, `evidence/krn-roadmap-r8/` and `krn/krn.py/experiments/`; query those prefixes before rerunning an experiment. Public docs receive sanitized examples, plots and aggregates with their provenance; raw logs and per-run samples stay in the lake.
