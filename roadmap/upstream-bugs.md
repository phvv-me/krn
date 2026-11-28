## Bugs and requests to send to the vendors {#upstream-bugs}

**Owner, 2026-11-17.** "Keep track of all bugs to send to apple, Nvidia and so on."

### Apple {#upstream-apple}

| # | Finding | Evidence | State | Next |
|---|---|---|---|---|
| A1 | Metal 4.1 `interleave` and `deinterleave` fail at pipeline creation on the M4 Pro: "unlowered function call to air.interleave.i16" | The Developer Forums post; Apple confirmed it as a bug there on 2026-11-12 and asked for a Feedback Assistant report | ready, then lost: the report text was in `/tmp` and is gone | Rebuild the text from the forum post; the owner files it; record the FB number here |
| A2 | `sqrt` on the GPU returns the float above the exact root for a value converted from `f16` inside the kernel: 0.2197265625 gives 0.46875003, and the same value read from an `f32` array gives 0.46875 | #tower-half, "Found on the way" | seen | Reduce to AIR text and a Metal launch without krn; decide whether the conversion or the root is at fault |

### NVIDIA {#upstream-nv}

| # | Finding | Evidence | State | Next |
|---|---|---|---|---|
| N1 | The fast `cosf` of the device is less exact than the CUDA manual states: 4.04e-7 against 3.59e-7, 59,942 inputs over the bound | Verified with numba-cuda, without krn (2026-11-12) | rechecked, then lost: the folder was in `/tmp` and is gone | Rebuild the numba-cuda file and its output; write the text for the owner |
| N2 | The 46 `__nv_fp128_*` functions cannot be called from NVVM IR: the call compiles and nvJitLink reports an undefined reference; the functions exist only inside `cicc` and `libnvrtc.so` | `tmp/upstream-reports/nv-fp128-functions-not-linkable/` (RTX 5080, CUDA 13.5, libNVVM 2.0) | seen | A request, not a bug: ask for the functions as a device bitcode library, as libdevice is. Reduce to an NVVM IR file compiled through cuda-python |

### Tools {#upstream-tools}

| # | Finding | Link | State |
|---|---|---|---|
| T1 | ty: an overload with a bare type variable in a union with a generic class | astral-sh/ty#4984 | sent 2026-11-09; the maintainer's workaround is applied |
| T2 | ty: an earlier report of the same family | astral-sh/ty#4983 | closed: fixed in ty 0.0.104 |
| T3 | ty: check time grows exponentially with the nesting depth of calls to an overloaded generic function | [astral-sh/ty#5041](https://github.com/astral-sh/ty/issues/5041) | sent 2026-11-16; a fix was merged the same day (about 20 times faster at 8 nested layers, by the maintainer's comment) and the issue stays open, since deep nesting is still slow. It is in no release yet (krn runs ty 0.0.104 of 2026-11-13): on the next release, upgrade, time `krn-ty`, and loosen its 600 s bound in `mb.toml` if it holds |

### Libraries the benchmark compares with {#upstream-libraries}

Found by the math cases of the benchmark (#surface-compare). Nothing here is ours to send unless the last column says so.
