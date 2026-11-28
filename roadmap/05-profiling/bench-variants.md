## [ ] Hardened benchmarks: precisions and sparsity as variants {#bench-variants}
Depends: #bench-examples #bench-languages
Refs: ../08-numeric-formats/dot-precision.md, ../08-numeric-formats/quantization.md, ../10-sparse-search/

### The variant axis
Each example folder may declare variants in `common.toml`; a version file stays one file and runs once per variant it supports.
```toml
[variants.f16]            dtype = "float16"                   # inputs, outputs and the oracle's rounding
[variants.bf16]           dtype = "bfloat16"
[variants.f32_tf32]       dtype = "float32"   precision = "tf32"
[variants.f64]            dtype = "float64"
[variants.i8_i32]         dtype = "int8"      accumulate = "int32"
[variants.fp8_e4m3]       dtype = "float8_e4m3" scale = "block32"
[variants.sparse_2_4]     dtype = "float32"   sparsity = "2:4"      # A pruned 2:4 along K
[tolerance.f16]           rtol = ...  atol = ...                      # per variant, from the format's epsilon

### Where it makes sense
- Reductions, scans, softmax, layer norm and elementwise (23, 26, 40, 47, 88, 89): f64 (where the device has it), f32, f16, bf16, plus int32 and int64 for sum and cumsum, with the contract that sums accumulate wide.
- GEMMs (1, 16): f64, f32 exact, f32 with TF32, f16 and bf16 with f32 accumulate, int8 with int32 accumulate, fp8 on cards that have it (Ada and Blackwell), block-scaled fp8 and fp4 (the pending 640 example) and 2:4 structured sparsity.
- New sparse folders in the same format, each with a gold route: `S1_spmv_csr` (cuSPARSE through `torch.sparse` and CuPy, MPS on Apple), `S2_spmm_block_sparse`, `S3_matmul_2_4` (cuSPARSELt through `torch.sparse.to_sparse_semi_structured`; krn has the 2:4 pruning of example 710 and `krn.la.sparse`), at several densities.

### The capability matrix
A page `docs/benchmarks/capabilities.md` and a table per example: rows are variants, columns are languages, one block per machine; each cell is `correct` (with the median), `unsupported: hardware` (the device lacks the format: bf16 or fp8 where absent, fp64 rates, sparse tensor cores), `unsupported: language` (the stack has no path), `failed` or `timeout`, never blank. The headline numbers per machine: variants covered per language out of the variants the hardware supports, and krn's tokens for the whole variant set against each kernel language's (one generic krn file against one rewritten file per variant). The speed leaderboard is computed per variant and shown beside the f32 one.

### Order
1. The axis in `kbench`: `[variants]` loader, items per (version, size class, variant), a `variant` column in records, per-variant tolerance, the capability matrix in the report. First slice: sum (47), softmax (23) and cumsum (89) in f16, bf16, f32 and f64 for krn, torch and NumPy where the dtype exists.
2. krn's versions made generic over the element type (`E: Scalar`) so one source serves every variant; competitors get the variants they can express (Triton and torch first).
3. GEMM variants (tf32, bf16, f16, int8, fp8) with the dot precision modes.
4. The sparse folders and the 2:4 GEMM.

### Measured, kb size class, 2026-11-12 (all rows correct; medians; torch is the library route)
| Example | Machine | krn | torch | nvmath | krn against torch |
|---|---|---:|---:|---:|---|
| M1 f64 GEMM (krn emulated, 2048 cube) | RTX 4090 | 2.03 ms, 8.5 TFLOP/s | 14.3 ms | 2.20 ms | 7.1 times faster |
| M1 f64 GEMM | RTX 5080 | 2.55 ms, 6.7 TFLOP/s | 21.8 ms | 2.80 ms | 8.5 times faster |
| M1 f64 GEMM | RTX 3090 | 4.52 ms, 3.8 TFLOP/s | 31.2 ms | 31.2 ms (native) | 6.9 times faster |
| S3 2:4 sparse GEMM (4096 cube, f16) | RTX 4090 | 5.60 ms, 24.5 TFLOP/s dense-equivalent | 0.775 ms (cuSPARSELt) | | 7.2 times slower |
| S3 2:4 sparse GEMM | RTX 3090 | 8.38 ms, 16.4 TFLOP/s | 1.86 ms | | 4.5 times slower |
| S3 2:4 sparse GEMM | RTX 5080 | 8.95 ms, 15.4 TFLOP/s | 2.86 ms | | 3.1 times slower |

### 2:4 sparse GEMM after the restructure, 2026-11-12 (agent-reported, to be re-measured by the next leaderboard run)
The generator is now one function over a `Tiling` (block tile, warp layout, K steps per stage, stage count, fragment path): a 128 by 128 block of 8 warps, each warp a 64 by 32 tile of 16 `mma.sp` fragments, a three-stage `cp.async` ring with two K steps per stage (86.6 KB of dynamic shared memory, one block per SM), `ldmatrix` for the fragments and one vector shared-memory load of the metadata run per fragment per stage. Results are bit-identical across tilings (the K order is the same), and the integration test passes on the RTX 4090, 3090 and 5080.
| Card | Before | After | cuSPARSELt (torch, same run) |
|---|---:|---:|---:|
| RTX 4090 | 5.61 ms | 0.710 ms | 0.758 ms |
| RTX 3090 | 8.38 ms | 1.65 ms | 1.957 ms |

### Correction, same day: the bench-harness comparison above does not survive a common protocol
The agent re-timed every sparse row with one script and one protocol for both sides (L2 flush, CUDA events, median of 200 samples, 4096 cube): krn's generator is faster than the earlier 5.61 ms, but cuSPARSELt is ahead on f16 on both cards, so the line above that says krn is "slightly faster than cuSPARSELt" holds only under the bench harness's own timing of the two routes, where it measured 0.710 against 0.758 ms; a third protocol (warm cache, batches of 20 calls) also has cuSPARSELt faster (0.46 against 0.73 ms on the 4090). Until the two timers are reconciled (task #harness-audit), the claim is: the restructure brought krn from 7 times slower to within about 1.2 to 1.4 times of cuSPARSELt on f16.
