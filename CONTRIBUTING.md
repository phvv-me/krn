# Contributing

## What we must do

The rules below are numbered and dated; this list says which ones a change meets, in the order a change meets them.

1. **Write the shortest correct kernel.** Parameters need no annotation, conversions and constants are the compiler's, a tile's sizes are plain int arguments, and `items(x)` covers every axis (rules 7, 52 and 53). Performance comes first and tokens second.
2. **Keep the public surface small.** One way to do a thing, no switch or opt-in flag, private code in `krn._internals`, vendor code under `krn.lang.<vendor>` (rules 5, 6, 14 and 52).
3. **Run everywhere or refuse by name.** What a target lacks raises an error that names the feature, the target, why, and what to do instead (rule 14).
4. **Prove it on the devices.** Evidence is a working example, an integration test against an independent reference, or a property over a whole input space, run on every device krn lists; no unit tests, mocks or emulators (rules 27 to 29).
5. **Trust only BEST for the leaderboard.** A speed claim needs a replicated campaign over several devices, number types and size classes, fitted by BEST (rule 54).
6. **Keep results in the lake.** Evidence is written under `evidence/`, ingested and evicted; nothing lands in `/tmp` or the tree for good (rule 36).
7. **Keep decisions local.** The roadmap owns current priorities. Source and tests specify behavior. The lake owns measurements.
8. **Profile first.** A question about speed starts with `explain()` and the profiler, and a cause is written down only once a measurement showed it (rules 61 to 63).
9. **Fix the mechanism.** A repair serves every program of its kind, and the device's own numbers decide, never a card's name (rules 64 to 66).
10. **Leave krn smaller.** What a change replaces goes in the same change (rule 67).
11. **Commit at each green gate, ask before publishing.** Tags, releases and anything outside this repository need the owner's word, and so does paid compute (rules 34 and 35).

## Design principles

The reasons behind the rules, in the order they decide a design question (owner, 2026-11-12).

1. **A type states what changes meaning or dispatch; the compiler reads everything else from the arguments.** Element type, rank and the storage kind (dense, packed, block-scaled, sparse) are types, because the operation tables are keyed by them and a mistake there changes the numbers. Layout, alignment, extents and strides are facts of the actual arguments: they enter the specialization key at capture, never the type.
2. **Optional means inferred, assertable and never silent.** With no declaration the compiler adapts to what it is given and says what that cost (a copy with its bytes, an uncoalesced load). A declaration (`Annotated`) is an assertion: a violation is a named error, never a conversion.
3. **One idea, one family.** Quantized, packed and block-scaled formats (`MXFP4`, `NVFP4`) describe elements. A tensor’s storage type describes how to find those elements.
4. **Standard names.** A format or layout takes the name its field uses, as an acronym when there is one: `CSR`, `CSC`, `COO`, `BSR`, `NM`, `MXFP4`. Every standard name stays supported. A token-compact alias of the same object (`mx4`, `mx8`, `nv4`) may sit beside it when it costs fewer tokens and names nothing else (`NF4` is QLoRA's NormalFloat4, so it is never used for NVFP4); the alias is never a second type (owner, 2026-11-12).
5. **Specialize quietly, refuse loudly.** A new layout or shape recompiles without ceremony; a mix that changes numbers (precision), a pattern that does not hold (2:4) or a feature the target lacks raises an error that names the cause and the explicit way out.
6. **Hidden by default, inspectable always.** Tile layouts, swizzles and fragment orders belong to the compiler, as in Triton; `x.layout`, a kernel's `explain()` and the profiler show what it chose, and an expert interface for writing layouts can come later without changing the default.

## Decisions and rules

The one text of what has been decided, and by whom and when. `AGENTS.md` and `CLAUDE.md` only load this file, so a rule is written here and nowhere else (owner, 2026-12-26).

### Product

1. macOS and Linux only; no Windows branch, table or test (owner, 2026-11-02).
2. No command line and no verbs; cyclopts appears only in the maintenance tools under `krn._internals` (owner, 2026-11-02). Runtime behavior is set with `krn.configure`, and a child process that needs a setting applies it itself.
3. No pydantic: value types are `@value`, IR nodes are `@node`, and an ABC subclass with value boilerplate is a `Record` (owner, 2026-11-02 and 2026-11-07). `value` is frozen and keyword-only, `node` is frozen and slotted, and both live in `krn._internals.dataclass`. A `Record` cannot be slotted, so an IR node stays a `@node`. Invariants go in `__post_init__`, and facts computed once are `functools.cached_property`. Never use `typing.NamedTuple`.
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
   - `@` is the general product: the compiler picks, per device, dtypes and size class, the fastest correct route among a vendor library call (a whole-kernel product, or one whose epilogue the library fuses), a device-side library inside the kernel, and krn's own matrix-unit code (the route when the product is fused with other work); the choice is a static rule read from the sizes, the types and the device's facts (`krn.hw`), its constants measured once a device by `tests/hardware/heuristics` and nothing tuned or timed at run time (owner, 2026-12-11: "remove all tuning in favor for helion approach"), `explain()` names it, and `.on` can pin it (owner, 2026-11-26).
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
   - For the explicit SYRK software experiment, use `engine="integer"` with MXFP4 or MXFP8. Keep integer block products, higher-precision preparation and verification visible in the trace. Require a real GPU, measure both original and encoded error, and keep these results separate from native rows. The rule below still governs native requests.
   - f64 on the Apple GPU is refused with an explained error, never emulated (owner, 2026-11-08).
   - A type under 8 bits that a target can only emulate is refused with an explained error, never decoded into a wider type: the 4-bit and 6-bit float codes, packed `f4e2m1x2`, and the block-scaled formats built on them (NVFP4, MXFP4) run on the target's own instruction (sm_120a, sm_121a) or raise: a conversion or an operation in a kernel, a block-scaled product, a host product of such tensors, a scaled operand, a quantizer or dequantizer, a packed tensor and a board row. 8-bit codes (MXFP8) and half keep the warning of 11-18 (owner, 2026-12-10: "nvfp4 should never been enabled on mac... it should just raise an error, we had already decided that emulated types under 8 bits raise error").
   - A reduction returns the operand's type by default, whatever it accumulates in internally: `Tile[f16].sum()` is `Tile[f16]`, accumulated in f32. A sum of flags is a count in i32 (owner, 2026-12-24). `Acc=` changes only the accumulator, `D=` only the result (owner, 2026-11-09; this replaces the dtype=f32 default of numerics Q1).
   - Attention takes its precision from the type and the device (owner, 2026-12-23: "we need to consider dynamic precision per dtype and look for even faster solutions"). Over a half type each weight is rounded once, to V's type, and the products add in f32. Where a card adds f16 products twice as fast (`sm_86`, `sm_89`, `sm_120a`), an f16 call of 512 keys or more adds those of one key tile in f16 and the tiles in f32. The tests hold an output within one rounding of its row's weighted mean of |V|, two with f16 sums, and `Reproducibility.REPEATABLE` keeps f32.
   - krn supports at least every libdevice function, each with a proper docstring. A function has one name, and its `method` argument picks the version: `"approx"`, the fastest there is and the default where its error is small, `"precise"` or `"native"`, which alone can be missing (owner, 2026-12-24: "remove krn.fast actually and only have krn.math"). The precise form takes a software fallback where a target lacks it, as on Apple. Hashing and other numerically useful helpers (as in NumPy and SciPy) are welcome where they earn their place (owner, 2026-11-09).
   - The formal math and library semantics (names, result types, precision, fast forms, errors, masked lanes, subnormals, refusals, docstrings) live in roadmap/01-language/math-semantics.md; a change edits both (owner, 2026-11-09).
   - Rounding names: `round` rounds half to even, as Python and NumPy do; `round_away` rounds half away from zero, as C's `round`, libdevice's `__nv_round` and Metal's `round` do (owner, 2026-11-09).
   - Performance first: krn follows the device's own behavior, NVIDIA's where vendors differ, and matches it elsewhere only when that is cheap. Floating point is IEEE (inf and NaN, no NaN checks by default); float-to-integer conversion of a NaN or out-of-range value stays checked (owner, 2026-11-09; math-semantics rules 11 to 14).
   - Metal's tan at 5 ULP on huge arguments is accepted. The benchmark gains a measured-precision metric that reports real ULP per function and target (owner, 2026-11-09).
   - Typing never uses `object` or `Any`; prefer precise types, even if only `Container` or `Sequence` (owner, 2026-11-09).
   - Operations are typed in one file: the `.py` holds each operation's scalar, Tile and Tensor overloads and its real krn body, so there is one signature list. No ignore silences a checker, in a line or in `pyproject.toml` (rule 41). No placeholder bodies: no `todo()` anywhere, and a `raise NotImplementedError` only where a target has no directive for the operation, naming the feature, the target and what to do instead. A declared operation's body is real krn code, or calls `intercepted_by_capture(name)` (capture lowers it at its call) or `native_only(name)` (no host or portable form, only a target lowers it), both from `frontend/declarations.py`; an abstract method is marked `@abstractmethod` with a `...` body (manager, 2026-11-13, applying the owner's follow-the-recommendations ruling to the 191 stubs; owner, 2026-11-13, narrowing the raise to target-specific directives). Bugs found in third-party tools are filed upstream with a minimal reproduction, or an existing issue gets a short comment (owner, 2026-11-09; this replaces the same day's stub-file decision).
   - Type parameters are bound by keyword at the call, `matmul(a, b, Acc=T.f16)`.
   - Kernels accept the names of Python's built-ins (max, min, abs, sum, round and the rest), with the same names in `krn.math` replacing longer ones such as maximum. Short names and acronyms are preferred.
   - Types never say "bool": the one-bit type is `u1`, with aliases such as `vu1`. The alias family covers every width krn supports.
   - One function, `T.info(dtype)`, gives any type's limits on the host and inside kernels: bits, min and max, plus eps, tiny and resolution for floats. It merges torch's finfo and iinfo.
   - Three loops share one grammar, `for idx in name(tensor or extents)`: `items` (one element per thread, rank 1 to 3), `tiles` (one tile per block; it replaces `block.tile`) and `chunks` (an axis walked in order with loads overlapped; it replaces `pipelined`). `range` and `enumerate` work inside kernels wherever they are needed.
   - `x.map(f)` is a chainable method, and elementwise kernels may also return a comprehension.
   - Constructors take the shape first, as NumPy and torch do: empty, zeros, ones, full, eye, arange, linspace, tril and triu, and the *_like forms, the same on devices and inside kernels. Their dtypes are flexible through type parameters.
   - Renames: maximum and minimum become math.max and math.min; reciprocal becomes recip; popcount, leading_zeros, first_set and reverse_bits become popc, clz, ffs and brev; add_sat becomes saturating_add; ceildiv becomes math.cdiv; types live under `T` only.
   - `krn.atomic`, `krn.warp` and `krn.simd` (true packed-lane operations) are portable. Each function lowers to the native instruction where the hardware has one and to software where it does not, refusing by name only what no software route can give, and `explain()` shows which path each call took. Raw vendor intrinsics live in `krn.lang.nv`, `krn.lang.apple` and the other vendor modules and fail by name elsewhere, so there is no top-level `krn.intrinsics`; its portable bit operations join `krn.math`.
   - Kernels may use `math.inf` and `-math.inf`. `round` keeps the float type.
   - In arithmetic a flag (`u1`, what a comparison returns) is the number 0 or 1, as Python's `bool` is (owner, 2026-12-24). `True + True` is 2 in i32, `n + (x > 0)` stays in the type of `n`, and `(a > 0).sum(1)` counts. `&`, `|`, `^` and `~` keep flags as flags. Integer narrowing keeps the low bits, so `.to(T.u1)` turns 2 into `False`: write `!= 0` for a nonzero test.
8. NumPy arguments are copied to the device and back automatically (owner, 2026-11-07). A call with host arrays only runs on the default device; a call on device tensors runs where they live; a call mixing tensors of two devices is refused by name (owner, 2026-11-08, replacing the 2026-11-07 refusal of device-less host calls).
9. A backend is an object with `is_available()` and `unavailable_reason()`, never a string (owner, 2026-11-07).
10. `kernel.run_on_all_devices(...)` launches one kernel on every device at once with free threading, not a loop; its two-device proof waits for the CPU and iGPU backends (owner, 2026-11-07 and 2026-11-08).
11. Everything runs on the device, with no speed loss; device bounds checks come at no cost where they are provable (owner, 2026-11-07).
12. Arithmetic follows IEEE 754 and ISO two's complement as the hardware does, performance first (owner, 2026-11-09: "we should keep int unchecked because this kind of slowdown is unnaceptable. If we can make this cheaper, then do it"): no FMA contraction unless the numeric settings allow it; literals keep the tensor dtype under compile-time range checks; integer arithmetic and integer narrowing wrap; float arithmetic gives IEEE inf and NaN; the explicit `checked_*` and `saturating_*` forms raise or clamp, and are kept as cheap as possible. Only an operation whose hardware result is undefined or differs across vendors stays checked (float-to-integer conversion, integer division by zero); see roadmap/01-language/math-semantics.md. Reductions return the operand's dtype with an f32 accumulator for floats of 32 bits or fewer, f64 for f64 and the operand type for integers (owner, 2026-11-09; `Acc=` and `D=` each change only their own type, through checked conversions). The explicit forms keep Rust's names, `checked_*` and `saturating_*`; plain operators wrap, so no `wrapping_*` spelling is needed (owner, 2026-11-09, superseding the checked default of 2026-11-08). A literal out of its type's range raises `OverflowError`. Attention over a half type rounds each weight once, to V's type, and adds the products in f32, or in f16 within one key tile where the card adds halves twice as fast (owner, 2026-12-23). Results of a kernel are device values until the host asks for them.
13. Reduction order is a mode of `krn.configure(reproducibility=...)`: `native` (the default) lets each target reorder a reduction for speed, so the CPU may vectorize it; `repeatable` pins the order; `portable` uses one canonical order on every target. A target never reorders beyond what the mode allows (owner, 2026-11-08).
14. A feature a target lacks raises an error naming the feature, the target, why the hardware lacks it and what to do instead; never silently, never as a warning (owner, 2026-11-02). krn generalizes so that most of it runs on any hardware; what is unique to one vendor (the Neural Engine, a vendor's matrix instructions, CUDA graphs, clusters) lives in a module named after the vendor under one parent, `krn.lang.nv`, `krn.lang.apple`, `krn.lang.amd`, `krn.lang.intel`, `krn.lang.qc` and so on, never in the portable core. The vendor key is spelled `nv` everywhere, and `warp` keeps its name, with the warp size as a target detail (owner, 2026-11-08).
15. Profiling has no root switch: a session fills everything that needs no permission, the general profiler warns with FeatureUnavailable or MissingPermission when it cannot reach a feature, and a direct device reading such as a temperature raises (owner, 2026-11-07).
16. Debugging has no switches: a `breakpoint()` in a kernel implies the debug build, line tables are always on, and the device debugger builds on cuda-gdb with Python's attachable debuggers (owner, 2026-11-07).
17. Torch's dispatcher and autograd are reused through optional adapters; krn has no autograd engine of its own and never requires Torch (accepted roadmap contract).

### Backends

18. We never write C, C++, CUDA C, Metal Shading Language, HIP C++ or OpenCL C ourselves, in files or in strings. A tool that generates or compiles C inside itself is fine, so CUDA-Python is free to use in full; vendor C ABIs are called through Python bindings or ctypes (owner, 2026-11-06, clarified 2026-11-08). One exception (owner, 2026-11-19: "it is fine to write C++ if it is just calling a function like __nv_exp2"): a wrapper of one line a function that only calls a vendor header's own function, so that it links into a kernel, held in one file, `src/krn/_internals/nv/header_link.py`, and reached as `krn.lang.nv.<header>.<function>`. The other backends build on hip-python, FlyDSL, Mojo and MAX, llvmlite and numba. `tests/conftest.py` refuses a session that finds C-family source in `src`, `tests` or `examples`.
19. krn's own IR printed to LLVM IR is one route among several; other backends (CUDA-Python, Mojo, MAX and more) are supported too, for flexibility. Rust only if it is really needed (owner, 2026-11-08).
20. A backend may keep its quirks: its expected differences in results (FMA contraction, denormals, fp64, reduction order, transcendental accuracy) and in performance are documented per backend, and krn's own routes stay strict (owner, 2026-11-08).
21. A backend that brings only disadvantages (more dependencies, larger installs, lower speed, correctness issues) is not implemented (owner, 2026-11-08). The backend comparison table shows every cost of each alternative, so the judgement rests on numbers: dependency download and install size, system prerequisites, start-up and first-compile time, per-call overhead, kernel time, memory, lines of code, strictness, platforms and license. krn's backends range from very small to very large, and the table shows which is which (owner, 2026-11-08).
22. CUDA and Apple GPU are the current accelerated execution paths. Admit each additional backend by its capability and correctness evidence.
23. The Apple GPU route requires Xcode and its Metal Toolchain, for `metal-as` alone since krn writes the metallib itself (2026-12-24); an Xcode-free route waits for an LLVM bitcode downgrader, as an alternative for when the toolchain causes problems (owner, 2026-11-08).
24. The NPU's purpose is lower power. krn first exposes it in `krn.lang.apple.npu` (rule 14) as an open, experimental surface (its programs, buffers shared with the GPU, events, and precisions beyond fp16 such as int8 and fp8), so calling it from CPU or GPU code and splitting one op across it and the GPU can be tried before any placement policy is fixed (owner, 2026-11-08).
25. Julia is deferred as a backend: `_julia.jl` stays the benchmark's Julia version on Apple and NVIDIA, and its designs are borrowed where useful. AMD goes through Mojo or hip-python (owner, 2026-11-08).
26. Use the train order in the [roadmap](roadmap/README.md). CPU is a correctness reference. AMD and Intel require independent qualification.

### Evidence and tests

27. No emulator and no simulator: they give fake results (owner, 2026-11-07).
28. No unit tests, and few tests (owner, 2026-11-07; owner, 2026-12-24: "reduce specific unit tests for now since the api keeps changing and focus on more general integration tests like the benchmark problems"). The gate is the product: `krn-board` checks krn's version of every leaderboard folder at its smallest size on every device of a host, and the examples follow. A test stays in `tests/integration` only where it reaches at least 20 lines of krn that no folder, example or other test reaches, or shows what reach cannot (memory held, threads, replay); `tests/properties` holds two generators of random programs. Each test runs the public API on every device `krn.devices()` lists against an independent reference (NumPy, Python integers or a closed form), names no internal and expects no vendor. A bug becomes a case of a leaderboard folder or an example, never a test of the function that held it. No fakes, no mocks (owner, 2026-11-07). A bug is reproduced as a case of a leaderboard folder, a contact program or an example, never as a test of the function that held it.
29. A feature is verified the way a user runs it: the example as a script on each card. Skips and capture-only runs are not evidence (2026-11-07).
30. Examples sit flat in `examples/working/` and `examples/planned/`, named `NNN_group_what.py`, with the groups 0 baseline, 1 language, 2 numerics, 3 diagnostics, 4 threads, 5 tiles, 6 dense, 7 workloads, 8 async, and 9 debugging and profiling (owner, 2026-11-07).
31. The examples are krn's benchmark, and the leaderboard is `tests/bench/`, in this repository with every competitor's code (owner, 2026-11-27); its L1 problems come from KernelBench, which krn does not own, and keep its numbers as their provenance. Each becomes a folder `NNN_group_what/` holding:
    - `common.toml`, constants only;
    - `common.py`, the reference every version is checked against, and `_numpy.py`, NumPy's version;
    - one version per kernel language: `_krn.py`, `_cuda.py` (cuda.core and Numba-CUDA-MLIR), `_cutile.py`, `_cute.py`, `_triton.py`, `_helion.py`, `_tilelang.py`, `_tilus.py`, `_mojo.mojo` and `_julia.jl`;
    - reference versions in array libraries: `_torch.py`, `_jax.py` and `_cupy.py` (CuPy through array operations and `cupy.fuse` only, never C-string kernels);
    - `_numba.py`, Numba on the CPU, for CPU runs. `_cuda.py` is Numba-CUDA-MLIR alone (`from numba_cuda_mlir import cuda`, NVIDIA's MLIR-based Numba): numba-cuda is in maintenance mode with no Python 3.15 (NVIDIA/numba-cuda#902), and krn carries none of it (owner, 2026-11-30: "remove numbacuda entirely from the KRN project").

    Every language feature gets a short example of its own, so each one is tested on the devices and measured by every benchmark metric. The leading underscore keeps a version from shadowing the package it imports. Every version, krn's included, is the shortest correct form, and every version meets the standard under Benchmark examples below (owner, 2026-11-08).
32. Every closing round runs the whole `krn-ci`, `krn-board` and the hardware suite on each card, never a per-file subset (2026-11-07). A change of the language (a new refusal, a renamed form, another default) is not done until `krn-board` passes with it: a refusal added on December 18 broke six folders and was seen on December 24.
33. A roadmap item closes only after an independent review checks the route its examples take, not only their pass count (2026-11-07).

### Process

34. Commit at each green gate, with one word as the message, and push (owner, 2026-12-26: "you can commit with one word message and push"). A gate is green when `krn-fast` passes, with `krn-board` for a change of code and `krn-contact` too for a change of the language. Never go around the commit hook, never force a push, and stage only the files of the change. Tags, releases, packages, datasets and the site need the owner's explicit word each time.
35. Owned runners only; paid jobs, rentals and GPU credits need an owner-approved campaign and cap. Loki (formerly Crimson) runs CUDA research on the RTX 3090 identified by UUID in `tests/hardware/ab/devices.toml`. Its ordinal changed from 1 to 0. Never use the former AIZK card.
36. Results go to the lake: they are written under `evidence/`, enter the lake through `mb data lake ingest` and leave the tree at once with `mb data lake evict`, and the lake keeps table data only (owner, 2026-11-06 and 2026-11-07). krn has no `tmp` or `scratchpad` folder: scratch lives in the system's temporary directory (owner, 2026-11-29).
37. Development does not depend on AIZK. Keep durable project decisions in the repository and measurements in the lake. A local memory index is disposable.
38. The manager maintains the active plan in roadmap/README.md. Replace stale state and keep earlier task IDs searchable. Only the manager edits the roadmap. What the owner says about krn's plans, state or direction is written there, never in an agent's memory (owner, 2026-11-30).
39. Python 3.14 through Mainboard; a newer minor enters only after its lanes pass (standing).
40. Acronyms stay uppercase in class names (`CUDADevice`, `GPU`, `NPU`); vendors are `nv`, `apple`, `amd` and `intel` in identifiers and `NV`, `Apple`, `AMD` and `Intel` as class names, and "NVIDIA" appears only in prose (owner, 2026-11-09). Functions, methods and variables stay snake_case, and third-party packages (`nvidia-*`) keep their own spelling.
41. No print, `typing.Any` or `object` annotations, and no ignore of any kind (owner, 2026-12-19: "Remove all noqa or ignores from the krn codebase"): no `noqa`, `type: ignore`, `pyrefly: ignore`, `ty: ignore`, `fmt: skip` or `isort: split` in a line, and no per-file relaxation, rule ignore or override in `pyproject.toml`. A finding is fixed in the code, the stub or the language; a checker bug is filed upstream and the code is written the way the checker accepts. A cast only where a checker cannot follow correct code, with its reason in the docstring.
42. A behavior change updates README.md, and the site in `../krn.dev` when its pages change. No changelog before 0.1: keep the current decisions in the roadmap.
43. Typing is PEP 695 only (owner, 2026-11-11): no Generic, TypeVar, TypeVarTuple, ParamSpec, TypeAlias or typing aliases of builtins; ruff UP and TID251 enforce it.
44. Annotations are read through `annotationlib` (`krn._internals.annotations`), never `typing.get_type_hints`, `__annotations__` or `from __future__ import annotations` (owner, 2026-11-11).
45. Rank is a literal in `Tensor[E, R, Storage]` and `Tile[E, R]`. Use `from typing import Literal as L` and ranks `L[0]` through `L[8]`. Omitting storage means dense. Keep `Vector[E]` and `Matrix[E]` as dense aliases. Extents are runtime values. Use `Annotated` for optional assertions.
46. The element type is `Scalar | Format`: packed and block-scaled formats (`MXFP4`, `NVFP4`, `MXFP8`, `Int4`) are element types of the one `Tile` and `Tensor`; there is no `QTile`. Standard names are canonical and compact aliases (`mx4`, `mx8`, `nv4`) are the same objects. Arithmetic on a format is an explicit row or a named refusal, and `dequantize` and `quantize` are explicit (owner, 2026-11-12).
47. Use a nominal storage class in `Tensor[E, R, Storage]`. Use `Rows[E]` when the kernel requires only row iteration. Name `Csr`, `Coo`, `Ell`, `Bsr` or `NM` when access depends on that representation. Pattern types such as `N2M4` specialize the kernel. Keep pruning, conversion and unpacking explicit. Test incompatible calls, reflection and repeated dispatch across representations.
48. Layout is optional and inferred. Its class (axis order, unit stride, alignment, divisibility, broadcast strides) is read from each argument and keyed into the specialization; a declaration with `Annotated` (`RowMajor`, `ColMajor`, `Aligned[N]`, `Axes("m", "k")`) is an assertion checked at launch with a named error, and the compiler never copies silently (owner, 2026-11-12).
49. Mixing is classified by what it changes: layouts mix freely, sparse formats mix where an operation row exists, and precisions never mix silently in a product: an unlike-dtype product needs a row keyed by (A, B, `Acc=`, `D=`) or a named refusal (owner, 2026-11-12; `roadmap/01-language/mixed-inputs.md`). Scalar and elementwise operands join by rule 53.
50. A roadmap item is accepted when 2 or 3 working examples use it and pass correctly, each asserting on the result or the expected refusal (owner, 2026-11-13). Per-item integration tests are not the route to acceptance; the test folders are being reorganized to one sub folder per example. Items about tooling, releases or contracts that no example can use are accepted on their own named evidence.
51. Host tensors are made like torch: top-level `krn.tensor(obj, dtype=None, device=None, copy=None)`, `krn.zeros`, `krn.ones`, `krn.full`, `krn.eye`, `krn.empty`, `krn.arange` and the `*_like` forms, with `dtype` and `device` optional keywords (the default device is `krn.device()`). `krn.tensor` accepts any object implementing the interop protocols (DLPack, `__array_interface__`, `__cuda_array_interface__`, the buffer protocol, sequences and scalars), not only NumPy; `from_numpy`, `from_dlpack` and the device-first factory methods are removed (owner, 2026-11-13).
52. Organize by domain. Use krn.hw for hardware, krn.math for math, krn.nn for neural operations and krn.la for linear algebra. Shared operations live in krn.ops. Register a specialized body with @name.on(condition) on one krn.ops.General. Call vendor libraries and headers through krn.lang.<vendor>.<library>.<function>. Order bodies by measured static rules. Tile sizes stay plain integer parameters with defaults, overridable in brackets. Use krn.trace() to observe execution across operations. Preserve ordinary dispatch, replay and error behavior. Test callbacks, declined routes and the untraced path. Never add a trace function for one operation.
53. Conversions are inferred (owner, 2026-11-27: "too many manual castings"; 2026-12-01: "we should not be opening ourselves to mistakes when the compiler is the one that knows how to do it best"). The compiler writes every conversion that loses no value: a literal adopts the type it meets and a literal local widens until its type holds it, two integers of one signedness or two floats where one holds the other join in the wider, and an operand takes the integer type its enclosing operation, variable, destination or parameter expects. A conversion that can change a value (narrowing, int and float, signedness) stays written, and the compiler refuses its absence with an error that names it. A kernel names a type only where the type is its meaning and nothing else in the code determines it: a parameter's domain (`fmix(x: u32 | u64)`), a requested width (`load(data, at, u64)`), the zero or all ones of a requested type (`kind(0)`); `Const` is not written.
54. Only a replicated BEST campaign can establish wins. Aim for at least 80% of eligible GPU cells across seven sizes, seven types, seven devices and seven compressed layouts (7777). The devices are the M5 Ultra (a main focus, owner, 2026-12-23), RTX 5080, RTX 3090, GH200, Thor, Radeon R9700 and Arc Pro B70; the M4 Pro and RTX 4090 are measured beside them, outside the score. Compare the same logical inputs. Record stored and metadata bytes, conversion, observed nonzeros and route. Exclude dense storage from sparse comparisons. Show shortest, fastest, unchanged-source coverage and the overlap. Every size counts. See [measurement](roadmap/benchmark.md).
55. An asynchronous function starts with `a` (owner, 2026-12-02: "The rename was to start async functions with 'a' like acopy"): `krn.acopy`, `nv.acopy` and `amemcpy`; the name of the instruction it emits, such as `cp.async`, stays inside the compiler.
56. krn is SIMT first (owner, 2026-12-08: "I am wondering if we should make krn a simt only library", settled as "ok, we can follow your recommendation"). The GPUs are the places krn is tuned for and the leaderboard's share counts. A CPU place is the reference device: it stays compiling and correct, runs the integration tests, replay and `breakpoint()`, and its leaderboard rows are still written and read apart from the share. It is no longer tuned: no vendor BLAS route, no repeat-launch path under its launch floor and no calibration of its fan-out; a wrong result or a plain defect there is still a bug to fix.

57. Measure every train on both revisions. Prioritize sustained throughput and warmed latency. Record first-use and cold timings separately for later optimization. Keep correct coverage, peak memory, implementation and kernel tokens, complexity and required controls. Inspect each device for regressions. A screen cannot close a train.
58. Start with the smallest low-level capability that unlocks the workload. Preserve a simple inferred form. Verify two users before expanding a general API. Explicit physical choices are requirements. Separate a trace of actual fallback from a proposed plan.
59. Keep names direct and functions small. Start docstrings with one sentence about behavior. Add only non-obvious units, effects, numeric constraints or refusal conditions. The only comments are `TODO` and `FIXME` (owner, 2026-12-19: "remove all comments in general and just leave TODO or FIXME"): names, types and docstrings say what a line means, `python -m krn._internals.comments --write src tests examples docs` removes the others, and a test session refuses to start while one is left. Put measured history in receipts. A TODO names the missing case and its check. A FIXME names the reproducer and removal condition.
60. Keep the entire roadmap under 200,000 bytes. Update the current plan in place. Preserve stable milestone numbers for the example and site exports.

### How we work

Each rule comes from something that went wrong ([the record](roadmap/approach.md#the-issues-in-our-way-of-working)) and names its check. "Judgment" means that no program checks it yet, so the reviewer does.

61. **Profile before you explain or change** (owner, 2026-11-29: "Can't you use a debugger or profiler to understand precisely what is happening?"; 2026-12-26: "We need to improve and use our profiler"). Read `explain()` for what the compiler chose, then profile the call. A cause counts once a measurement showed it. Until then it is a guess and is called one. When the profiler cannot answer, improve the profiler and not a script beside it. Check: judgment; a cause in the roadmap links its measurement.
62. **Know which time you are looking at.** Compiling, Python, waiting and the device are four different problems. A first call took 120 s on a busy host and 0.9 s alone. Check: judgment, until the profiler that is being built splits them.
63. **Time old and new in turn on a quiet device.** Look for other processes first, run each version at least twice, and accept medians that agree within 3%. A number carries its device, source, date and load. A busy machine can show that a result is right, never how fast it is. Check: judgment.
64. **A wrong value comes before everything.** A refusal that names the way out is better than a wrong value, and a slow right answer is better than a refusal. Find whether a wrong value changes from run to run, which elements it touches and by how much, before you name a cause. A tolerance is widened only with the owner's word and its reason beside it. Check: `krn-board` and `krn-contact --random`.
65. **Repair the mechanism, not the case.** No matcher for one refusal, no branch for one benchmark and no card's name in a rule. A choice between forms is stated in the device's own numbers, and judged on kernels and devices that were left out when it was made. Check: `tests/hardware/heuristics/choices.py` prints what the choices lose.
66. **Score on programs that nobody tuned for.** Once somebody has read a program's failure and repaired it, it counts as known. A new claim about flexibility needs new programs from other writers. Check: judgment.
67. **Leave krn smaller than you found it** (owner, 2026-12-26: "drop most things and dead code and focus on the bench examples with 7777"). Code stays when a leaderboard folder or a contact program reaches it, or when the owner asked to keep it. Before you write a helper, look in krn, in the house packages and in the dependencies we carry. The mechanism that a change replaces is deleted in the same change. Check: `krn-fast` fails when lines, the import cycle, unbounded caches or vendor repeats pass their limits. A limit only falls, and only the owner raises it.
68. **Compile time is a result.** A first call over 20 s fails `krn-contact`, and one over 10 s for each folder that runs side by side fails `krn-board`. Check: both.
69. **Check more than the smallest size.** `krn-board` runs the smallest one, and two failures of December 26 showed only at the middle size. A merge also runs `krn-board --size small,mid` once on each kind of device. Check: judgment, until the gate does it.
70. **One track to its end, on every device.** Work that runs beside it gets its own worktree and its own files. Merge one copy at a time, with the whole board after each: a merge of copies that each passed has held five defects that no copy had alone. Check: `krn-board` and `krn-contact` after each merge.
71. **Bound and watch every long command.** Give it a time limit and run it in the background, look at it while it runs, and find out why it is slow instead of waiting. Stop what you started, orphans included, and nothing that others started. Never edit a tree that a run is reading. Check: judgment.
72. **Report what you looked at.** Say what was measured, on which devices, and what was not checked. A state is read at the time it is reported, and a count comes from a script. When something you said turns out wrong, say so in the next report. Check: judgment.

## Benchmark examples

The [measurement contract](roadmap/benchmark.md) governs every train and [family](tests/bench/families.toml).
One manifest owns the inputs, dtype rules, shape variants and independent reference.
Cases are grouped by operation, and each input rank, axis and algorithm that applies has its own size sweep.
Use equivalent mathematical work and output precision. Prefer a competitor's own source
with its revision and license, then the shortest idiomatic implementation and independent
review. State setup, tuning budgets, copies, preparation and strictness. An unavailable
version keeps its reason. Separate kernels from libraries and unsupported types from bugs.

Run one folder through pytest or use the family supervisor. Store the version, source,
environment, seed, protocol hash and clock with its results. Every source of custom work
belongs in the size comparison. Report missing counts as unavailable. The public view
uses the [reviewed export](roadmap/publication.md). Keep private receipts in the lake.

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
Every change:      mb run --timeout 1500 --env krn krn-board (4.5 minutes on the M5 Ultra)
A language change: mb run --timeout 3000 --env krn krn-contact --random 400 (programs that others wrote, with Python as the referee)
A shared path:     the whole device suite on one host before a commit (the capture, the IL passes, the launch path)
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

The instructions file names the absolute paths on a `Files:` line and one check per letter; the review stays in `/tmp`, and its conclusions stay with the project.

## Retrieve and retain

Only data tables enter the lake (rule 36); conclusions stay with the project (rule 37). Query before materializing:

```sh
mb data query "SELECT path, sha256, size FROM lake.evidence WHERE path LIKE 'krn/krn.py/evidence/%' ORDER BY path"
mb data lake materialize <path>
mb data lake ingest <table dir> && mb data lake evict <table dir>
mb data lake check
```

Remote work declares its fetched output paths, keeps its job handle and verifies collection before releasing resources. Older material sits under `evidence/krn-cleanup-r9/`, `evidence/krn-roadmap-r8/` and `krn/krn.py/experiments/`; query those prefixes before rerunning an experiment. Public docs receive sanitized examples, plots and aggregates with their provenance; raw logs and per-run samples stay in the lake.
