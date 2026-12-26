# cuda.core ignores `device_code_optimize` for PTX without a warning

`cuda.core.Program` compiles a PTX module through the linker, and `ProgramOptions(device_code_optimize=...)` has no
effect there: the cubin is byte for byte the one the default options give, with `debug=True` or without, and nothing
says the option was dropped. `numba_debug`, which the linker also cannot honor, warns ("numba_debug is ignored for
code_type='ptx', which is processed by the linker"), so the two options behave differently for the same reason.

Seen 2026-12-06 while moving krn's cubin build from `Program(ptx, "ptx", options)` to `Linker`: krn's debug builds
passed `device_code_optimize=False`. They were not affected, since `debug=True` already turns ptxas's optimizations
off, and the build no longer passes the option.

## Repro

`repro.py` uses only `cuda.core` and the standard library. It compiles a small CUDA C++ kernel to PTX with NVRTC, then
compiles that PTX to a cubin under five option sets and prints each cubin's size, digest and warnings. Run twice on
gold (NVIDIA GB10, driver 615.71.09, cuda-core 1.3.1, cuda-bindings 13.5.0, Python 3.14.10, aarch64 Linux); both
runs printed `output.txt`:

```
default                                    9926 bytes cc0d2d6f42f5 warnings=[]
device_code_optimize=False                 9926 bytes cc0d2d6f42f5 warnings=[]
debug=True                                88892 bytes 92b2876fc361 warnings=[]
debug=True, device_code_optimize=True     88892 bytes 92b2876fc361 warnings=[]
numba_debug=True                           9926 bytes cc0d2d6f42f5 warnings=["numba_debug is ignored for code_type='ptx', which is process"]
```

Expected: `device_code_optimize` either reaches the linker (nvcc's `-G -dopt on` gives optimized code with limited
debug information, so the fourth cubin would differ from the third) or warns as `numba_debug` does. The
`ProgramOptions` docstring states no code type for it.

## State

Seen, checked twice, not yet searched in NVIDIA/cuda-python's tracker nor checked by a second reader, as the
upstream-issues rules require before a filing.
