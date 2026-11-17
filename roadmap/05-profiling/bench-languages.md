## [ ] Benchmark languages: every example against every language {#bench-languages}
Depends: #bench-examples
Refs: bench-examples.md, bench-harness.md

Owner order, 2026-11-11: "compare all examples with torch, numpy, jax, mojo, Julia, tilus, Helion, triton, CUDA-python, mlx, tilelang, hip-python and much more." Every `examples/kernelbench` folder gets one version per language that can run on an owned machine; a language that cannot run on a machine shows as `unsupported: <reason>` there, never blank. Size is ranked among kernel languages only (#bench-examples, 'Priority, kinds and what is compared'); speed is shown for all, against torch eager as the reference.

### The matrix
| Language | Kind | Runs on | Environment | State |
| --- | --- | --- | --- | --- |
| krn | kernel | M4 Pro, NVIDIA cards | `krn`, `krn-interop` | all folders |
| Triton | kernel | NVIDIA cards | `krn-interop` (comes with torch), `bench` | eight folders written, verified on the 4090 |
| numba-cuda, numba-cuda-mlir, CUDA-Python (`cuda.core`) | kernel | NVIDIA cards | `bench` (numpy < 2.5) | study versions of four examples exist |
| CuTe DSL, cuTile | kernel | NVIDIA cards (Ampere and newer; cuTile pins its toolkit) | `bench` | study versions exist |
| Helion | kernel | NVIDIA cards | `bench` | study versions exist |
| Tilus | kernel | NVIDIA cards | none on Python 3.14 | declared unsupported (hidet transpiler and apache-tvm-ffi); revisit per release |
| TileLang | kernel | M4 Pro (Metal), NVIDIA cards | `bench-metal`, `bench` | study versions exist; its Metal backend fails float16 tile loads (declared) |
| Mojo | kernel | M4 Pro, NVIDIA cards | `mojo` (child process) | study versions of four examples |
| Julia (Metal.jl, CUDA.jl) | kernel | M4 Pro, NVIDIA cards | `julia`, `bench-metal` (juliacall) | study versions of four examples |
| Pallas (JAX) | kernel | NVIDIA cards (Triton backend); Metal is experimental | `bench` | new |
| NVIDIA Warp | kernel | NVIDIA cards, CPU | new env | new |
| Taichi | kernel | M4 Pro (Metal), NVIDIA cards | new env | new |
| numba (CPU) | kernel | all hosts | `bench`, `bench-metal` | study versions exist |
| hip-python | kernel | AMD GPUs | none | `unsupported: no AMD GPU in the fleet`; versions are written when hardware arrives (the study's route, no C++) |
| torch, torch.compile | library | all | all | all folders (torch eager) |
| NumPy | library | all | all | all folders |
| JAX (`jax.jit`) | library | NVIDIA cards, CPU | `bench` | study versions exist |
| MLX | library | M4 Pro | new env (`mlx`) | new; custom Metal kernels in MLX are Metal source and stay out (no C-family source) |
| CuPy | library | NVIDIA cards | `bench` | study versions exist (array operations and `cupy.fuse` only) |

### How versions are written
CONTRIBUTING's fairness standard holds for every language: upstream examples first (the language's own tutorials and examples, with commit, path and license in `[provenance.<language>]`), an expert pass, the same tuning budget, strictness switches set to exact arithmetic or recorded in `[strictness]`, and a loss shown as a loss. The four study folders (`research/backend-study/examples/{000,100,520,600}`) already hold versions in most languages; they are adapted into the kernelbench folders for the same kernels (520 softmax rows for 23, 600 GEMM for 1 and 16) instead of rewritten.

### Running
Environments differ per language (numpy < 2.5 for numba-cuda, a CUDA 13.2 torch against cuTile's toolkit, Mojo and Julia toolchains), so the batch runs one job per (host, environment): krn and the libraries in `krn-interop`, the CUDA competitors in `bench`, Mojo in `mojo`, Julia in `julia`, the Mac competitors in `bench-metal`. Every environment carries `kbench` (the standalone harness, no krn import), so one pytest plugin, one protocol and one record format serve all of them, and the report pools the records by machine.

### Order
1. `kbench` extracted from `krn.bench` (done 2026-11-11: packages/kbench, no krn import; krn's host registers under `kbench.hosts`).
2. Language drivers in `kbench` for Mojo (child process, JSON lines) and Julia (juliacall), and timers for torch, MLX and JAX.
3. Wave A on the cards: numba-cuda, CUDA-Python, CuTe, cuTile, Helion, TileLang, JAX, CuPy, numba across the eight folders.
4. Wave B on the Mac: MLX, TileLang (Metal), Mojo, Julia (Metal.jl), Taichi.
5. Wave C: Pallas, Warp, hip-python when AMD hardware exists, and the languages the owner adds.

### Beating the best, not a baseline (owner, 2026-11-12)
The first full round showed krn behind torch eager on speed, and the owner's worry is that the competitors are under-optimized, so a win would prove little. Three additions keep the contest honest:
- **Tuned variants.** `torch_compile` (torch.compile, mode max-autotune without CUDA graphs, library), `triton_autotune` (`@triton.autotune` over the tutorials' config sets, kernel) and `helion_autotune` (Helion's autotuner, kernel) sit beside their untuned bases; the tuning budget is stated in each `[provenance.<language>]`, and tuning runs in warmup, never in timing.
- **Gold.** `gold` is, per problem and platform, the best publicly known implementation (a vendor library route such as cuBLAS or CUB, or a published kernel from Liger-Kernel, FlashInfer, the Triton and CUTLASS examples; study in `/tmp/krn/study/gold.md`, moved here when settled), with its repository, commit and license in provenance. krn's goal is to beat it at its best.
- **Speed of light.** The leaderboard carries `% of speed of light` from a peak table with provenance (#sol-metrics), so a language is ranked even where torch has no correct row, and a number above the spec peak is flagged, never hidden.
- **Profile mode** (`--bench-profile`, built on `mainboard.profile`): after the timed measurement, one captured run of the call records kernels launched, GPU time against wall time, the top kernel, the bound class and the achieved rate; CUPTI sees every kernel on NVIDIA whatever the language, so Triton, CuTe, cuTile, Helion, torch and krn are profiled the same way. Apple GPU has no activity API for the foreign frameworks (krn has its own Metal capture), and Mojo and Julia run in child processes: those rows say `profile_unavailable` with the reason. Capture is never part of timing.
