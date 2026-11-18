## Bugs and requests to send to the vendors {#upstream-bugs}

**Owner, 2026-11-17.** "Keep track of all bugs to send to apple, Nvidia and so on."

One row a finding. A finding is sent only by the rules of the `upstream-issues` skill: reduced to a file that uses the vendor's own tools and none of ours, run twice on the latest release, and rerun by a second reader. Apple's and NVIDIA's trackers need the owner's account, so those rows end as a text ready to paste. The files of each row are kept in `tmp/upstream-reports/` until the lake is back.

States: **seen** (observed through krn, not reduced), **reduced** (a file without krn shows it), **rechecked** (a second reader reran it), **ready** (the text is written for the owner), **sent** (with its number or link), **closed**.

### Apple {#upstream-apple}

| # | Finding | Evidence | State | Next |
|---|---|---|---|---|
| A1 | Metal 4.1 `interleave` and `deinterleave` fail at pipeline creation on the M4 Pro: "unlowered function call to air.interleave.i16" | The Developer Forums post; Apple confirmed it as a bug there on 2026-11-12 and asked for a Feedback Assistant report | ready, then lost: the report text was in `/tmp` and is gone | Rebuild the text from the forum post; the owner files it; record the FB number here |
| A2 | `sqrt` on the GPU returns the float above the exact root for a value converted from `f16` inside the kernel: 0.2197265625 gives 0.46875003, and the same value read from an `f32` array gives 0.46875 | #tower-half, "Found on the way" | seen | Reduce to AIR text and a Metal launch without krn; decide whether the conversion or the root is at fault |
| A3 | A lazy `or` whose second operand holds a checked conversion gives the wrong flag in one kernel on the GPU, and the right one on the CPU | `tmp/upstream-reports/apple-lazy-or-checked-conversion/count_probe3.py` | seen | First rule out krn's printed AIR: compare it with the CPU's IR for the same kernel. It may be A6 again, a branch on a flag: try the flag as a stored value |
| A4 | The first launch of an `airy` kernel in `f32` takes 56 s in the Metal compiler | The math table's record of `airy`, `f32`, `apple_m4` | seen | Save the AIR of the kernel and time `metal` alone on it; a compile-time report needs the file and the time |
| A5 | The GPU reads a subnormal `f32` as zero | `target.denormal_flushes`, measured | not a bug by Metal's specification, which does not promise subnormals | None: krn documents it and warns |
| A6 | A branch on the overflow flag of `llvm.umul.with.overflow.i16` goes the wrong way on the GPU: it is taken where the wrapped product is nonzero (`1 * 1` takes it, `256 * 256` does not). The same flag stored as a value is right, and so is the same branch on the 32-bit flag and on every other 16-bit overflow intrinsic (`smul`, `uadd`, `sadd`, `usub`, `ssub`) | `tmp/upstream-reports/apple-umul-overflow-i16-branch/`: `kernel.ll` (AIR text, 3 kernels) and `main.swift`, with no krn; run twice, and rerun from the report's text by a second reader on 2026-11-18 (M4 Pro, macOS 27.2.1, Xcode 27.1) | ready: `FEEDBACK.md` in that folder is the text to paste | The owner files it; record the FB number here. krn reads the overflow of a `u16` product from its quotient on Metal (`product_by_quotient`), so nothing waits on the fix |
| A7 | Pipeline creation fails ("Compilation failed") for a kernel that calls `llvm.uadd`, `sadd`, `usub` or `ssub.with.overflow.i8`; the 2 8-bit products and all 6 16-bit intrinsics compile | `tmp/upstream-reports/apple-umul-overflow-i16-branch/all-intrinsics/` (24 kernels, a branch form and a value form of each) | seen | Reduce to one kernel and keep the error text. krn does not print these 4: its 8-bit checks read the wrapped result |

### NVIDIA {#upstream-nv}

| # | Finding | Evidence | State | Next |
|---|---|---|---|---|
| N1 | The fast `cosf` of the device is less exact than the CUDA manual states: 4.04e-7 against 3.59e-7, 59,942 inputs over the bound | Verified with numba-cuda, without krn (2026-11-12) | rechecked, then lost: the folder was in `/tmp` and is gone | Rebuild the numba-cuda file and its output; write the text for the owner |
| N2 | The 46 `__nv_fp128_*` functions cannot be called from NVVM IR: the call compiles and nvJitLink reports an undefined reference; the functions exist only inside `cicc` and `libnvrtc.so` | `tmp/upstream-reports/nv-fp128-functions-not-linkable/` (RTX 5080, CUDA 13.5, libNVVM 2.0) | seen | A request, not a bug: ask for the functions as a device bitcode library, as libdevice is. Reduce to an NVVM IR file compiled through cuda-python |
| N3 | libNVVM refuses `llvm.sqrt.f128` as an unsupported library call while it expands `fp128` arithmetic | The same folder | seen | Goes in N2's text |
| N4 | The manual defines `__byte_perm` over 3 bits of each selector, and the `PRMT` instruction that implements it reads the fourth bit as a sign fill | #tower-cuda-close | seen | Measure what `__byte_perm` itself returns for selectors 8 to 15 through numba-cuda; it is a report only if the function and its manual differ |

### Tools {#upstream-tools}

| # | Finding | Link | State |
|---|---|---|---|
| T1 | ty: an overload with a bare type variable in a union with a generic class | astral-sh/ty#4984 | sent 2026-11-09; the maintainer's workaround is applied |
| T2 | ty: an earlier report of the same family | astral-sh/ty#4983 | closed: fixed in ty 0.0.104 |
| T3 | ty: check time grows exponentially with the nesting depth of calls to an overloaded generic function | [astral-sh/ty#5041](https://github.com/astral-sh/ty/issues/5041) | sent 2026-11-16; a fix was merged the same day (about 20 times faster at 8 nested layers, by the maintainer's comment) and the issue stays open, since deep nesting is still slow. It is in no release yet (krn runs ty 0.0.104 of 2026-11-13): on the next release, upgrade, time `krn-ty`, and loosen its 600 s bound in `mb.toml` if it holds |
| T4 | LLVM, x86: the back end stops on an assertion while compiling a kernel of `bf16` values for an AVX2 host (`SelectionDAG.cpp:7844`, "Shift operators return type must be the same as their first arg", llvmlite 0.50, LLVM 22.1), and the process aborts | `tmp/upstream-reports/llvm-x86-bfloat-shift/module.ll`: the module krn hands to LLVM for `multigammaln` of a `bf16` (3,300 lines, 960 KB with its tables) | seen again on 2026-11-18 and reproduced 3 times on pedro-cvlab with that module; `f16` and every other function measured compile. Not reduced: the first sighting (`modf`) did not reproduce by hand-written IR | Reduce the module to a function anyone could write, search llvm/llvm-project, then file. Until then `multigammaln` refuses a `bf16` by name (`_internals/half.py`) |

### Libraries the benchmark compares with {#upstream-libraries}

Found by the math cases of the benchmark (#surface-compare). Nothing here is ours to send unless the last column says so.

| # | Finding | Link | State |
|---|---|---|---|
| L1 | MLX: `mx.expm1` on the Apple GPU is up to 665 units of the last place off in `f32` (at x = 19.4; 3.1 units on its CPU), and `mx.erf` 5 to 13 units for arguments above 0.93: the argument reduction drops the low part of ln 2 | ml-explore/mlx#4765, filed by another user | closed 2026-10-31, after the last release (0.32.4, 2026-10-14), so the MLX row of `E1_expm1` fails until the next release; reproduced twice on 0.32.4 (`/tmp/krn/issues/1-mlx-expm1`), nothing to send |
| L3 | NumPy: `np.spacing` of a negative `float16` returns the gap toward zero with a plus sign (`np.spacing(np.float16(-1.0))` is 0.0004883), where `float32` and `float64` return the gap away from zero with the sign of the value (-1.1920929e-07) | none found in 4 searches of numpy/numpy | seen on NumPy 2.5.4 (`/tmp/krn/issues/2-numpy-spacing-half`); to reproduce on 2.5.5, have a second reader confirm, then send. krn follows the `float32` rule in every type, and the table's reference now takes the gap from `nextafter` |
| L2 | JAX on the CPU: `sinh` and `cosh` 7 to 8.5 units, `exp2` 15 units near the top of [-30, 30], in `f32` | not searched | measured by one lane, not verified; search before anything is sent |
