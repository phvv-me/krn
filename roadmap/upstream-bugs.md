## Bugs and requests to send to the vendors {#upstream-bugs}

**Owner, 2026-11-17.** "Keep track of all bugs to send to apple, Nvidia and so on."

### Apple {#upstream-apple}

| # | Finding | Evidence | State | Next |
|---|---|---|---|---|
| A1 | Metal 4.1 `interleave` and `deinterleave` fail at pipeline creation on the M4 Pro: "unlowered function call to air.interleave.i16" | The Developer Forums post; Apple confirmed it as a bug there on 2026-11-12 and asked for a Feedback Assistant report | ready, then lost: the report text was in `/tmp` and is gone | Rebuild the text from the forum post; the owner files it; record the FB number here |
| A3 | `makeComputePipelineState` fails for a kernel given as AIR that calls `llvm.uadd.with.overflow.i8`: `metal-as` and `metallib` accept it, then the compiler service stops with `XPC_ERROR_CONNECTION_INTERRUPTED` ("unable to legalize instruction" in the system log) | [upstream/apple-add-overflow-i8-pipeline](upstream/apple-add-overflow-i8-pipeline/) (`FEEDBACK.md`, `SHORT.md`, `kernel.ll`, `main.swift`, outputs) | ready: the Feedback Assistant text is written | The owner files it; record the FB number here |
| A4 | A branch on the overflow flag of `llvm.umul.with.overflow.i16` goes the wrong way on the Apple GPU: `1 * 1` takes the overflow branch and `256 * 256` does not; the stored flag and the i32 form are right | [upstream/apple-umul-overflow-i16-branch](upstream/apple-umul-overflow-i16-branch/) (`FEEDBACK.md`, `SHORT.md`, `kernel.ll`, `main.swift`, outputs) | ready: the text is written | The owner files it; record the FB number here |
| A5 | A lazy `or` beside a checked conversion to `u32` gives another count than the same kernel without the lazy branch (`bf16` neighbors of `u32` values) | [upstream/apple-lazy-or-checked-conversion](upstream/apple-lazy-or-checked-conversion/) (`count_probe3.py`, a krn probe) | seen | Reduce to AIR text without krn; decide whether krn's lowering or the driver is at fault before writing anything |
| A6 | A kernel with a `double` parameter stops the Metal compiler service (`XPC_ERROR_CONNECTION_INTERRUPTED` "after multiple retries") where an error naming the unsupported type would do | Seen 2026-11-29 while typing a Python `float` parameter (krn now passes a `float` there) | seen | Reduce to an AIR file of one kernel; one report with A3 if the cause is the same legalizer stop |
| A7 | Requests, not bugs: `MPSMatrixMultiplication` has no bfloat16; MPSGraph has no transposed 3-D convolution (krn uses the data-gradient operation); an MPSGraph call of one small operation costs about 100 us | board 6, [board-campaigns.md](05-profiling/board-campaigns.md#board-6) | seen | Measure the 100 us outside krn (a Swift file) before asking |
| A2 | `sqrt` on the GPU returns the float above the exact root for a value converted from `f16` inside the kernel: 0.2197265625 gives 0.46875003, and the same value read from an `f32` array gives 0.46875 | #tower-half, "Found on the way" | seen | Reduce to AIR text and a Metal launch without krn; decide whether the conversion or the root is at fault |

### NVIDIA {#upstream-nv}

| # | Finding | Evidence | State | Next |
|---|---|---|---|---|
| N1 | The fast `cosf` of the device is less exact than the CUDA manual states: 4.04e-7 against 3.59e-7, 59,942 inputs over the bound | Verified with numba-cuda, without krn (2026-11-12) | rechecked, then lost: the folder was in `/tmp` and is gone | Rebuild the numba-cuda file and its output; write the text for the owner |
| N2 | The 46 `__nv_fp128_*` functions cannot be called from NVVM IR: the call compiles and nvJitLink reports an undefined reference; the functions exist only inside `cicc` and `libnvrtc.so` | [upstream/nv-fp128-functions-not-linkable](upstream/nv-fp128-functions-not-linkable/) (RTX 5080, CUDA 13.5, libNVVM 2.0) | seen | A request, not a bug: ask for the functions as a device bitcode library, as libdevice is. Reduce to an NVVM IR file compiled through cuda-python |

| N3 | Open question, not yet a report: a loop that loads 2, 3 or 4 tiles a pass runs at 21 warp cycles an instruction on the RTX 5080 and the same loop at 8 a pass, or loading 2 tiles of one element first, at 11 to 14, with the same 74.85% L1 hit rate | `krn.profile.providers.nv.nsight.counters` on the forms of [features-behind.md](05-profiling/features-behind.md) | seen 2026-11-29 | Read the SASS of both forms; it is ours until the SASS says otherwise |

Every report's files live in [`roadmap/upstream/`](upstream/), one folder a finding (owner, 2026-11-29: no `tmp` folder in krn). A new finding gets its folder and its row on the day it is seen, before any workaround.

### Tools {#upstream-tools}

| # | Finding | Link | State |
|---|---|---|---|
| T4 | LLVM 22.1.0, x86: the sign bit of a `bfloat` loaded from memory stops the back end (`SelectionDAG.cpp:7844`) | [upstream/llvm-x86-bfloat-shift](upstream/llvm-x86-bfloat-shift/) | not filed: LLVM 23.1.0 and trunk compile it; krn meets it until llvmlite moves past 22 |
| T1 | ty: an overload with a bare type variable in a union with a generic class ([upstream/13-ty-bare-typevar-union-with-tile](upstream/13-ty-bare-typevar-union-with-tile/)) | astral-sh/ty#4984 | sent 2026-11-09; the maintainer's workaround is applied |
| T2 | ty: an earlier report of the same family | astral-sh/ty#4983 | closed: fixed in ty 0.0.104 |
| T3 | ty: check time grows exponentially with the nesting depth of calls to an overloaded generic function | [astral-sh/ty#5041](https://github.com/astral-sh/ty/issues/5041) | sent 2026-11-16; a fix was merged the same day (about 20 times faster at 8 nested layers, by the maintainer's comment) and the issue stays open, since deep nesting is still slow. It is in no release yet (krn runs ty 0.0.104 of 2026-11-13): on the next release, upgrade, time `krn-ty`, and loosen its 600 s bound in `mb.toml` if it holds |

### Libraries the benchmark compares with {#upstream-libraries}

Found by the math cases of the benchmark (#surface-compare). Nothing here is ours to send unless the last column says so.
