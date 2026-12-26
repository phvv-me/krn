# Warp chooses PTX by the CUDA it was built with, then compiles with the NVRTC the process loaded

Warp emits PTX when the driver is no older than its toolkit and CUBIN otherwise
(`Device.get_cuda_output_format`, `warp/_src/context.py`). Its toolkit version is `wp_cuda_toolkit_version()`, "CTK
version used to build the core lib". conda-forge's `warp-lang` links `libnvrtc.so.13` dynamically, so when the process
has already loaded a newer `libnvrtc.so.13` (PyPI's `nvidia-cuda-nvrtc`, which the environment carries for torch's
cu132 build and cuTile; which library loads it first is not yet traced), Warp compiles with that one and its PTX is
newer than the build version promised:

```
ptxas application ptx input, line 9; fatal   : Unsupported .version 9.5; current version is '9.4'
Warp CUDA error 222: the provided PTX was compiled with an unsupported toolchain. (in function cuda_load_module_image)
Exception: Failed to load CUDA module '...' (device='cuda:0', block_dim=256, ...)
```

Seen 2026-12-04 on a GH200 MIG slice of Miyabi-G (driver PTX 9.4): conda-forge `warp-lang 1.20.0 cuda134` with PyPI
`nvidia-cuda-nvrtc 13.5.37` loaded first; every Warp row of four leaderboard folders failed to load its module (job
4390677). With NVRTC 13.2 in the same process the same rows ran `correct`. The kernel cache
(`~/.cache/warp/1.20.0`) keyed those modules without the NVRTC version, so after the environment moved to NVRTC 13.4
the next job loaded the same PTX 9.5 again and failed alike (job 4390989) until the four modules were deleted.

## Workaround in this workspace

The `bench` environment holds PyPI's compiling side of the toolkit (NVRTC, nvcc, NVVM, tileiras, runtime, crt) at the
minor of the conda CUDA that conda-forge's Warp build pins, 13.4, so one NVRTC minor is loaded whichever library loads
it first (`mb.toml`, `[envs.bench.python.dependency-overrides]`).

## Report

A request rather than a bug, since Warp's own wheels link NVRTC statically and a mixed environment is ours: to
NVIDIA/warp, decide the output format from `nvrtcVersion()` of the NVRTC actually loaded, so a dynamically linked
build cannot emit PTX its driver refuses. Reduce first to a file of a few lines (load PyPI's newer
`libnvrtc.so.13` with `ctypes` before `import warp`, launch one kernel) on a host whose driver is older than that
NVRTC.
