# cuBLASLt picks a tensor-core kernel for a half matrix-vector product on Hopper, and loses its accuracy

A float16 product of a 4096 × K matrix by a K × 1 vector, with `COMPUTE_32F` and a float32 result, has a largest error
of 4.63e-2 against float64 at K = 100,000 on a GH200 (Miyabi-G, a quarter MIG slice, cuBLASLt 13.10), where the GB10
gives 3.74e-4 on the same inputs. The GH200's heuristic picks algorithm 66 (`MATMUL_TILE_128x8`,
`MATMUL_STAGES_64xAUTO`, custom option 1, cluster 4×1×1, no split, no workspace); the GB10's first pick is algorithm
13, which uses no tensor cores. Disallowing split reductions (`reductionSchemeMask` none) changes nothing, and krn's
own call, krn's call with the repeatable contract and nvmath-python's call all give the same 4.63e-2.

Seen 2026-12-05 through L1_004 (matrix-vector) of board 9, whose float16 and bfloat16 cells at K = 10,000 fail
correctness on the GH200 only (krn-121), then through `tests/hardware/matvec_half_routes.py` (job 4395443).

A whole GH200 (132 SMs, job 4395553, `output-gh200-full.txt`) agrees with the quarter slice (job 4395545,
`output-gh200-mig.txt`): its first pick is algorithm 66 too, with tile 64×8, cluster 2×1×1 and a split of 2, which
halves the error to 9.25e-4 at K = 10,000 and gives 1.11e-2 at K = 100,000 (tile 128×8, split 4). The FMA algorithm 13
that the same heuristic offers under the mask without tensor cores gives 1.85e-5 and 7.20e-5 there, 50 and 150 times
less, and float32 inputs give the FMA values under any mask.

| GH200 | K | first pick | its largest error | first FMA pick | its largest error |
| --- | --- | --- | --- | --- | --- |
| quarter | 10,000 | 66, tile 128×8, no split | 1.89e-3 | 13, no split | 2.31e-5 |
| quarter | 100,000 | 66, tile 128×8, no split | 4.63e-2 | 13, no split | 3.74e-4 |
| whole | 10,000 | 66, tile 64×8, split 2 | 9.25e-4 | 13, split 8 | 1.85e-5 |
| whole | 100,000 | 66, tile 128×8, split 4 | 1.11e-2 | 13, split 16 | 7.20e-5 |

## What the error is

The repro runs the heuristic's first four algorithms of each class. On the GB10 (`output-gb10.txt`), the algorithms
without tensor cores give 1.1e-4 to 3.7e-4 at K = 100,000, and the same values as float32 inputs give the same; the
tensor-core algorithm 21 gives 3.2e-3 to 1.5e-2, and its error is biased toward zero (a mean pull of 6e-4 to 2.8e-3
toward zero, against 1e-7 to 1e-6 either way for the others). That bias is what accumulation by round toward zero
gives, which is how the tensor cores round their float32 accumulator (Fasi, Higham, Mikaitis and Pranesh, "Numerical
behavior of NVIDIA tensor cores", PeerJ Computer Science 2021, https://doi.org/10.7717/peerj-cs.330, for Volta,
Turing and Ampere). A chain of K / 16 such additions without a split grows the error with K, which matches 1.89e-3
at K = 10,000 and 4.5e-2 at K = 100,000 on the GH200.

So the hardware behaves as documented by that work, and the finding is the heuristic's choice: for a matrix-vector
product, which is bound by memory, a tensor-core kernel buys no speed and costs two orders of magnitude of accuracy.

## Reproduce

`repro.py`, nvmath-python and NumPy only:

```sh
pip install nvmath-python[cu13] numpy
python repro.py
```

It prints, for K = 10,000 and 100,000, float16 and float32 inputs, and the masks any, no tensor cores and tensor cores
only (`MatmulPlanPreferences.numerical_impl_mask`), each algorithm's id, tile, stages, split and cluster, its largest
error against float64, and its mean error toward zero. On the GH200 it ran as `krn-check-gh200-cublaslt-mig` (a
quarter GH200) and `krn-check-gh200-cublaslt-full` (a whole one), with `CUBLASLT_LOG_LEVEL=5`
(`tests/hardware/checks-1205-matvec.toml`; the logs are in the lake under `evidence/bench/checks-1205/`).

## Report

A request to NVIDIA, not a bug (the owner files it; both GH200 runs agree). Ready to paste, with `repro.py` and the
three outputs attached:

> **cuBLASLt on sm_90 picks a tensor-core kernel for a half matrix-vector product, 50 to 150 times less accurate than
> the FMA kernel it also offers.** With cuBLASLt 13.10 (nvmath-python 1.0.1, driver 615.71.09) on a GH200, a float16
> 4096 × K by K × 1 product with `CUBLAS_COMPUTE_32F` and a float32 result gets algorithm 66 as the heuristic's first
> pick. Its largest error against float64 is 9.25e-4 at K = 10,000 and 1.11e-2 at K = 100,000 on a whole GH200, and
> 1.89e-3 and 4.63e-2 on a quarter MIG slice, where it uses no split. The FMA algorithm 13, which the heuristic offers
> once `CUBLASLT_MATMUL_PREF_IMPL_MASK` excludes tensor cores, gives 1.85e-5 and 7.20e-5, and the GB10 (sm_121)
> heuristic puts it first. The error of algorithm 66 is biased toward zero, as accumulation that rounds toward zero
> gives (Fasi et al., PeerJ Computer Science 2021, doi 10.7717/peerj-cs.330). Timed on a whole GH200 with 4096 rows,
> the FMA pick is faster at K = 10,000 (56.6 against 64.2 µs) and 1.3 times slower at K = 100,000 (290 against
> 224 µs). Expected: for N = 1 with `COMPUTE_32F`, a first pick whose accuracy
> matches float32 accumulation (an FMA kernel or a split), or documentation of `COMPUTE_32F` that says tensor-core
> accumulation rounds toward zero and loses accuracy with K. Reproduce: `pip install nvmath-python[cu13] numpy`,
> then `python repro.py`.

## For krn

A half product with a vector side asks the heuristic for algorithms without tensor cores (the `numerical_impl_mask`
of the repro, `CUBLASLT_MATMUL_PREF_IMPL_MASK` in the C API; `cublaslt.Units.allowed`, ready in a copy on December 5). Timed
on a whole GH200 (`units.py`, job 4395603), the FMA pick is faster at K = 10,000 and 1.3
times slower at 100,000, where the tensor-core result is 150 times further off. Timing the heuristic's first four FMA candidates does not close that gap (job 4395692): they run within
1% of each other at 100,000 and the heuristic offers only one usable FMA candidate at 2²⁰, so the ceiling is the FMA
algorithm itself (roadmap, board campaigns). krn's own
kernel (`Lib(matmul="ours")`) has its own limit at K = 100,000: 4.37e-3, 1.47 tolerances, on both machines, growing
linearly with K, which a pairwise or split accumulation removes.
