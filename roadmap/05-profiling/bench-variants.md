## [ ] Hardened benchmarks: precisions and sparsity as variants {#bench-variants}
Depends: #bench-examples #bench-languages
Refs: ../08-numeric-formats/dot-precision.md, ../08-numeric-formats/quantization.md, ../10-sparse-search/

Owner idea, 2026-11-12: "harden the benchmarks by running them with various precisions and sparsity schemes where it makes sense and showing that krn can deal with all cases seamlessly." The flexibility argument is the one the speed table cannot make: a krn kernel is written once over `E: Scalar` and every dtype, accumulator, format and sparse layout is a type or a row of the operation table, while most competitors need a rewritten kernel, a different library or no path at all.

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
```
`f32` (exact IEEE) is the default variant and today's record. A variant fixes: the input dtype (drawn from the float64 stream and rounded to it, so every language sees the same values), the accumulator rule (`Acc=`, the roadmap contract: f32 for floats of 32 bits or fewer, i32 for int8), the dot precision (#dot-precision), the sparsity scheme, and a per-variant tolerance derived from the format (a stated multiple of its epsilon times the reduction length, never loosened to let a language pass). The oracle is always the float64 reference of the same quantized inputs.

### Where it makes sense
- Reductions, scans, softmax, layer norm and elementwise (23, 26, 40, 47, 88, 89): f64 (where the device has it), f32, f16, bf16, plus int32 and int64 for sum and cumsum, with the contract that sums accumulate wide.
- GEMMs (1, 16): f64, f32 exact, f32 with TF32, f16 and bf16 with f32 accumulate, int8 with int32 accumulate, fp8 on cards that have it (Ada and Blackwell), block-scaled fp8 and fp4 (the pending 640 example) and 2:4 structured sparsity.
- New sparse folders in the same format, each with a gold route: `S1_spmv_csr` (cuSPARSE through `torch.sparse` and CuPy, MPS on Apple), `S2_spmm_block_sparse`, `S3_matmul_2_4` (cuSPARSELt through `torch.sparse.to_sparse_semi_structured`; krn has the 2:4 pruning of example 710 and `krn.linalg.sparse`), at several densities.
Everything else does not get a variant: a variant that no language and no machine could meaningfully run is not declared.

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
Findings: krn's emulated FP64 matches nvmath's emulation within 10 percent where nvmath emulates (4090, 5080), and nvmath stays native on the 3090, where the emulation gives krn 6.9 times over native FP64. The 2:4 path is correct on three architectures (sm_86, sm_89, sm_120) and load-bound: one warp per 16 by 8 tile, no shared memory, no `ldmatrix`, no `cp.async`; staged block tiles and pipelined copies are the next step, and the gap to cuSPARSELt is the target. The small size class is launch-bound for every language and is not a speed statement.

### 2:4 sparse GEMM after the restructure, 2026-11-12 (agent-reported, to be re-measured by the next leaderboard run)
The generator is now one function over a `Tiling` (block tile, warp layout, K steps per stage, stage count, fragment path): a 128 by 128 block of 8 warps, each warp a 64 by 32 tile of 16 `mma.sp` fragments, a three-stage `cp.async` ring with two K steps per stage (86.6 KB of dynamic shared memory, one block per SM), `ldmatrix` for the fragments and one vector shared-memory load of the metadata run per fragment per stage. Results are bit-identical across tilings (the K order is the same), and the integration test passes on the RTX 4090, 3090 and 5080.
| Card | Before | After | cuSPARSELt (torch, same run) |
|---|---:|---:|---:|
| RTX 4090 | 5.61 ms | 0.710 ms | 0.758 ms |
| RTX 3090 | 8.38 ms | 1.65 ms | 1.957 ms |
| RTX 5080 | 8.95 ms | 0.98 ms | 2.97 and 3.26 ms |
What bought it, on the 4090: block-level staging and operand reuse (5.61 to 2.53 ms); the `cp.async` ring alone made it slower (3.29 ms) and `ldmatrix` alone did nothing at a 32 by 32 tile, because the barrier and wait per stage dominated; the large 128 by 128 tile with 16 fragments per warp amortized them (0.808 ms); two K steps per stage reached 0.710 ms. Open: the s8, u8, tf32, e4m3 and e5m2 rows still use the scalar small tiles (correct, not yet timed); the mid size class was not run; metadata copies are 8-byte chunks; an untested variant is a 128 by 128 block at one K step with three stages (two blocks per SM). The profile fields came back empty, so the limiter (8 warps per SM, the `ldmatrix` to `mma` dependency) is the agent's reading, not a measurement.

### Correction, same day: the bench-harness comparison above does not survive a common protocol
The agent re-timed every sparse row with one script and one protocol for both sides (L2 flush, CUDA events, median of 200 samples, 4096 cube): krn's generator is faster than the earlier 5.61 ms, but cuSPARSELt is ahead on f16 on both cards, so the line above that says krn is "slightly faster than cuSPARSELt" holds only under the bench harness's own timing of the two routes, where it measured 0.710 against 0.758 ms; a third protocol (warm cache, batches of 20 calls) also has cuSPARSELt faster (0.46 against 0.73 ms on the 4090). Until the two timers are reconciled (task #harness-audit), the claim is: the restructure brought krn from 7 times slower to within about 1.2 to 1.4 times of cuSPARSELt on f16.
| Row | RTX 4090 krn / cuSPARSELt | RTX 3090 krn / cuSPARSELt |
|---|---:|---:|
| f16 | 0.799 / 0.665 ms | 1.832 / 1.388 ms |
| bf16 | 0.736 / 0.721 ms | 1.746 / 1.492 ms |
| s8 | 0.497 / 0.419 ms | 1.133 / 0.794 ms |
| u8 | 0.498 ms (no torch route) | 1.106 ms |
| e4m3, e5m2 | 0.575 ms (no torch route) | refused by name (no sm_89) |
| tf32 | 1.648 ms (no torch route) | 3.188 ms |
Also done in that round: the A operand uses `ldmatrix` for every element width and B for 16-bit elements; any tiling over 99 KB of dynamic shared memory is rejected (the opt-in limit on sm_86, sm_89 and sm_120); ragged-shape and repeated-launch integration cases pass on the 4090 and 3090 (42 passed, 2 skipped each), not yet on the 5080; every candidate tiling is bit-identical to its scalar twin on random operands. Blocked: 8-bit and tf32 `B` fragments gather one element from each of four K rows (8-bit) and a 16-bit `ldmatrix` cannot do that; libNVVM rejected the 8-bit `ldmatrix` spellings in the 13.5 trial, so the fix is transposed staging of `B`. Not run: the mid size class and the 128 by 128 one-K-step three-stage variant. The profile fields were empty because the command never passed `--bench-profile`; with it, every device sample of the krn S3 row reads zero in kbench's statistics (`protocol.py:74`, a zero median), cause not yet known, so the limiter is still unmeasured.
