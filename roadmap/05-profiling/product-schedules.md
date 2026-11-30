## [~] The schedules of a product, measured {#product-schedules}
Depends: #features-behind #leaderboard-pytest
Refs: features-behind.md, leaderboard-pytest.md, board-campaigns.md

**From the owner, 2026-11-30.** "lets improve benchmarking to understand what is the best approach and implement for
fp4 and other data types too". This page is the benchmark of a tiled product's schedules, what it says, and what was
changed because of it.

### The sweep {#product-sweep}
[`product-schedules/sweep.py`](product-schedules/sweep.py) times one kernel, `acc += a[rows, ks] @ b[ks, cols]` in a
`pipelined` loop, at every point of a grid on a device's GPU: the stored type (float16, bfloat16, float32, fp8 e4m3,
fp4 e2m1), the shape (1024 cubed, 4096 cubed, 512 by 4096 by 4096), the tile (64x64, 128x64, 64x128, 128x128,
256x128), the K step (16, 32), the stage count (1 to 4) and the threads of a block (128, 256, 512). A point is one
JSON line: the steady time a call, the error against the float64 product of the stored values, the route the compiler
took (matrix unit or registers), the type it multiplied in and whether the stages were a ring. A point the compiler
refuses is a line that says why. 4,639 points on the RTX 5080 (sm_120a), the RTX 4090 (sm_89) and the M4 Pro's GPU,
2026-11-30, every result within 2e-3 of the reference. Rows: `krn/krn.py/evidence/sweeps/product/2026-11-30/` (in the
lake; `mb data lake materialize` brings them back), read with DuckDB over `read_json_auto`.

Run on a host from a frozen copy of the tree, with nothing else on the card:
`python roadmap/05-profiling/product-schedules/sweep.py <out.jsonl> [type ...]`. A point compiles a kernel, so the
whole grid takes about 90 minutes a card.

### The best schedule of each cell {#product-best}
Steady time a call in microseconds: the best with no stages, the best with stages, and the best schedule's throughput.

| Machine | Stored type | 1024 cubed | 4096 cubed | 512 by 4096 by 4096 | TFLOPS at the largest | Best schedule at the largest (tile, K step, stages, threads) |
|---|---|---|---|---|---|---|
| RTX 5080 | float16 | 55, 36 | 2,043, 1,426 | 301, 240 | 96 | 64x128, 16, 2, 128 |
| RTX 5080 | bfloat16 | 55, 34 | 2,309, 1,434 | | 96 | 128x64, 16, 2, 128 |
| RTX 5080 | fp8 e4m3 | 57, 61 | 2,013, 2,264 | 310, 329 | 68 | 128x128, 16, 1, 256 |
| RTX 5080 | fp4 e2m1 | 57, 61 | 2,014, 2,279 | 312, 330 | 68 | 128x128, 16, 1, 256 |
| RTX 5080 | float32 | 128, 98 | | 907, 721 | 24 | 64x64, 16, 4, 256 |
| RTX 4090 | float16 | 42, 29 | 1,619, 915 | 226, 137 | 150 | 128x128, 16, 4, 128 |
| RTX 4090 | fp8 e4m3 | 43, 47 | 1,552, 1,582 | 227, 256 | 89 | 64x128, 16, 1, 128 |
| RTX 4090 | fp4 e2m1 | 52, 51 | 1,797, 1,903 | 281, 281 | 77 | 128x128, 16, 1, 128 |
| RTX 4090 | float32 | 71, 66 | | 583, 485 | 35 | 64x128, 32, 2, 512 |
| M4 Pro GPU | float16 | 450 | 26,273 | 3,377 | 5.2 | 64x64, 32, 1, 128 |
| M4 Pro GPU | fp4 e2m1 | 503 | 28,226 | 3,670 | 4.9 | 128x128, 32, 1, 256 |
| M4 Pro GPU | bfloat16 | 494 | 28,980 | 3,733 | 4.7 | 64x64, 16, 1, 128 |
| M4 Pro GPU | fp8 e4m3 | 535 | 29,873 | 3,868 | 4.6 | 128x128, 32, 1, 256 |
| M4 Pro GPU | float32 | 493 | | 3,746 | 4.6 | 64x64, 16, 1, 128 |

A float32 product at 4096 cubed was left out on the cards (no matrix unit takes float32 there, and its ranking is
that of the smaller shapes). An Apple GPU has no asynchronous copy, so a loop that leaves `stages` out runs none there; a
written 2 runs a ring that plain loads fill through registers, which measured slower on the M4 Pro
([apple-study](../15-backends-bindings/apple-study.md#apple-ring-measured)). The Apple rows above store float32; the
product against its competitors at every size and type is [below](#apple-matmul-table).

### What the sweep says {#product-findings}
1. **The type a product is written in decided more than its schedule.** Before this day a product of two fp8, fp6 or
   fp4 tiles was folded element by element: 431 us at 1024 cubed on the RTX 5080 and about 5,000 on the RTX 4090 for
   fp4 and fp6, against 81 to 130 for the same product converted to float16 by hand. Fixed in the compiler (below).
2. **Stages pay for a stored float16 or bfloat16 and not for a converted type.** A float16 product gains 30 to 44%
   from 2 stages on both cards. A narrow type's ring holds the stored bytes and converts from its slot each step,
   and that is slower than no stages at the best schedule in 10 of 12 cells (fp8 at 4096 cubed on the RTX 5080: 2,013
   with no stages against 2,264). The single cell measured this morning (128x128 tiles, 32 of K, 128 threads: 2,994
   to 2,710) was not the best schedule. AUTO now takes no stages for a converted operand.
3. **2 stages are the safe count.** At 4096 cubed with 128 threads the best of 2, 3 and 4 stages are within 5% on
   both cards, and the medians over tiles are 1,599, 1,744 and 2,340 us on the RTX 5080: more stages lose where the
   tile is large. AUTO stays at 2.
4. **128 threads a block, the default, is right for the matrix unit.** Float16 at 4096 cubed, best over tiles: 1,426
   (128 threads), 1,587 (256), 1,851 (512) on the RTX 5080 and 915, 1,203, 1,266 on the RTX 4090. A converted type
   prefers 256 on the RTX 5080 (more threads convert), and float32 on the register route prefers 256 or 512.
5. **16 of K a step beats 32** by 5 to 12% at the large shapes, and the best tile is 64x128 or 128x128 on the cards
   and 64x64 on the Apple GPU. One fixed schedule, 64x128 tiles with 16 of K, AUTO stages and the default threads, is
   within 1.37 times the best in every cell of float16, fp8 and fp4 on the three machines and 1.09 times on average;
   64x64 is within 1.49 and 1.11.
6. **A narrow type costs 40 to 70% over float16 on a card** (fp8 against float16 at 4096 cubed: 2,013 against 1,426
   on the RTX 5080, 1,552 against 915 on the RTX 4090) and 7 to 20% on the Apple GPU. The cost is the conversion
   through shared memory, which the profiler showed in the morning (3.76 stalled warps a cycle on shared memory).
7. **Float32 has no matrix unit on a card**: the register route with 64x64 tiles is the best krn has (22 to 35
   TFLOPS), 4 times behind float16.
8. **A float16 output costs a round trip.** The accumulators leave by a direct store only into a tensor of their own
   type; a float16 output passes the product tile through shared memory, and at 64x128 tiles that tile does not fit
   the Apple GPU's 32 KB, so the product falls to the fold (read in `explain()`; 3.9 ms against 1.3 at 512 by 1024 by
   1024).

### Against the others: the leaderboard's square product {#product-leaderboard}
`tests/bench/L1_001_square_matmul` at 4096 cubed, steady median in microseconds, kbench, 2026-11-30, one session a
card and an environment (`krn/krn.py/evidence/bench/product-2026-11-30/`). The output is stored in the input's type
(float32 for fp8 and fp4), which the sweep's float32 output is not. "loose" passes the folder's tolerance and not its
agreement bound.

| Type | Card | torch | Triton | Triton autotuned | krn library | krn written | krn autotuned |
|---|---|---|---|---|---|---|---|
| float16 | RTX 5080 | 1,210 | 1,327 (loose) | 1,213 (loose) | 1,272 | 1,936 | 1,782 |
| float16 | RTX 4090 | 818 | 832 (loose) | 813 (loose) | 845 | 1,379 | 1,158 |
| bfloat16 | RTX 5080 | 1,210 | 1,318 | 1,208 | 1,267 | 1,935 | 1,782 |
| bfloat16 | RTX 4090 | 892 | 816 | 808 | 909 | 1,369 | 1,157 |
| float32 | RTX 5080 | 3,552 | 4,007 | 4,382 | 3,601 | 7,242 | 5,247 |
| float32 | RTX 4090 | 2,463 | 2,703 | 2,990 | 2,514 | over the run's 3 s | 3,728 |
| fp8 e4m3 | RTX 5080 | 370 | 863 | 666 | 516 | 2,305 | 2,016 |
| fp8 e4m3 | RTX 4090 | 455 (loose) | 692 (loose) | 508 (loose) | 551 (loose) | 1,660 | 1,562 |
| fp4 e2m1 | RTX 5080 | 4,218 | 3,686 | 2,348 | 1,427 | 2,294 | 2,020 |
| fp4 e2m1 | RTX 4090 | 2,977 | 2,380 | 1,655 | 1,029 | 2,041 | 1,871 |

- **The written kernel, before and after.** It converted every type to float32, so its half-type rows ran as the
  float32 row does (7,242 us on the RTX 5080). It now runs float16 in 1,936 (3.7 times faster) and 1,782 with the
  measured schedule.
- **Half types: 1.4 to 1.5 times behind Triton** with the measured schedule (1,158 against 813 on the RTX 4090). The
  sweep's best with a float32 output is 915 and 1,426, so about 20% of the gap is the float16 output's round trip
  through shared memory (finding 8), and the rest is the kernel itself.
- **fp8: 3 times behind Triton and 5 times behind torch on the RTX 5080.** Triton's fp8 row is faster than its own
  float16 row (508 against 813 on the RTX 4090): the product is bound by memory, and fp8 halves the bytes. krn's
  conversion through shared memory spends that gain and more. torch on the RTX 5080 runs cuBLASLt's native fp8
  product (370).
- **fp4: krn's library row is the fastest of all**, and the written kernel is level with autotuned Triton on the RTX
  5080 (2,020 against 2,348) and 13% behind on the RTX 4090.
- **float32: 1.5 times behind torch**, with no matrix unit to use; the register route is what krn has.
- The leaderboard cell is held by the library row in every one of these, by the rule of 1.43 times; the fp8 cell on
  the RTX 5080 is at 1.39.

### Changed because of it (2026-11-30) {#product-changes}
- **A product in a narrow float goes through the matrix unit.** Where both operands are one float type the unit does
  not take and the accumulator is float32, the matrix pass looks for a type the unit multiplies that holds every
  value of theirs (`Dtype.holds`: no more mantissa bits, a lowest value no finer, a largest no larger): float16 for
  fp8, fp6 and fp4 on an NVIDIA card and on the Apple GPU, float32 for bfloat16 on the Apple GPU until the same day's
  native bfloat16 fragments (below). The operands convert as they are staged, the product is the same product, and
  `explain()` names the type. RTX 5080, 1024 cubed, 128x128 tiles: fp8, fp6 and fp4 from 431 to 97 us with no stages.
  M4 Pro, bfloat16 at 4096 cubed: 35.7 to 29.0 ms through float32, then 26.2 ms (5.25 TFLOP/s) with bfloat16
  fragments the unit takes as stored.
- **A loop that leaves `stages` out takes no ring for a converted operand**; a written stage count still does.
- **The leaderboard's square product** (`tests/bench/L1_001_square_matmul`): the written version multiplies in the
  stored type and leaves `stages` out (it converted every type to float32 and took no stages), and `_krn_autotune.py` is a
  new row, `krn_autotune`, beside `triton_autotune` and `helion_autotune`: 11 schedules from this sweep (two of them
  for the M4 Pro's small products), the fastest chosen on the problem's own operands before the timed call.
- **A float16 or bfloat16 output no longer costs the Apple GPU a product tile in shared memory** (finding 8 is fixed
  there: 12% at 4096 cubed, [apple-study](../15-backends-bindings/apple-study.md#apple-narrow-output)); the
  cards still have it.

### The product on the M4 Pro against every competitor (2026-11-30) {#apple-matmul-table}
The owner's question: can krn's product be the fastest on the M4 Pro at every size we try. One process and one protocol
(`product-schedules/apple_table.py`): each route is set up on the cell's operands, the routes take turns in three rounds
of two batches of 0.15 s, and the table has the best mean call in microseconds, with a sample of rows of every result
checked against the float64 product of the stored values (the worst error of any route is the rounding of the stored
type: 3.8e-4 float16, 3.3e-3 bfloat16, 3.4e-6 float32, 1.1e-7 for fp8 whose output is float32). Evidence:
`krn/krn.py/evidence/apple-matmul/2026-11-30/final-<type>.jsonl`, with the baseline of the morning in `baseline.jsonl`.

The routes. **krn** is the written kernel (a `pipelined` loop over 64 by 64 blocks, K step 16, 128 threads, in the stored
type); **krn_autotune** is the best of 11 schedules chosen on the cell's operands; **krn_library** is `lib.matmul(a, b)`
after its contest (the route it took is below); **krn_mps** and **krn_npu** are the library pinned to MPS and to the
Neural Engine (which shares the output rows with MPS, [study](../15-backends-bindings/apple-study.md#apple-npu-built)).
The competitors are **MLX** (its steel GEMM), **MPS** (`MPSMatrixMultiplication` called directly, with the same buffers),
**MPSGraph** (a compiled graph executable) and **torch** (`torch.matmul` on `mps`). A dash is a route that refuses the
cell by name (MPS has no bfloat16 or 8-bit product, the engine multiplies in float16 and starts at 1024 cubed). The
last three columns are krn's fastest route, the fastest competitor and the second over the first (below 1 krn is
behind).

float16:

| shape (m, k, n) | krn | krn_autotune | krn_library | krn_mps | krn_npu | mlx | mps | mpsgraph | torch | best krn | best other | krn over other |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 x 256 x 256 | 27 | 15 | 74 | 73 | - | 27 | 33 | 88 | 26 | 15 (krn_autotune) | 26 (torch) | 1.74x |
| 512 x 512 x 512 | 75 | 74 | 74 | 73 | - | 75 | 52 | 170 | 69 | 73 (krn_mps) | 52 (mps) | 0.71x |
| 1024 x 1024 x 1024 | 452 | 452 | 351 | 368 | 347 | 379 | 368 | 791 | 384 | 347 (krn_npu) | 368 (mps) | 1.06x |
| 2048 x 2048 x 2048 | 3,362 | 3,311 | 1,324 | 2,840 | 1,315 | 2,849 | 2,840 | 5,567 | 2,855 | 1,315 (krn_npu) | 2,840 (mps) | 2.16x |
| 4096 x 4096 x 4096 | 26,644 | 26,046 | 10,506 | 22,821 | 10,385 | 22,561 | 23,291 | 49,054 | 22,682 | 10,385 (krn_npu) | 22,561 (mlx) | 2.17x |
| 8192 x 8192 x 8192 | 233,335 | 230,173 | 118,959 | 213,604 | 120,951 | 202,980 | 213,953 | 484,522 | 200,914 | 118,959 (krn_library) | 200,914 (torch) | 1.69x |
| 4096 x 4096 x 256 | 1,776 | 1,778 | 1,122 | 1,473 | 1,131 | 1,523 | 1,512 | 3,195 | 1,479 | 1,122 (krn_library) | 1,479 (torch) | 1.32x |
| 256 x 4096 x 4096 | 1,772 | 2,111 | 941 | 1,462 | 941 | 1,481 | 1,495 | 3,225 | 1,480 | 941 (krn_library) | 1,480 (torch) | 1.57x |
| 8192 x 1024 x 1024 | 3,428 | 3,471 | 1,317 | 2,830 | 1,317 | 2,857 | 2,854 | 5,221 | 2,842 | 1,317 (krn_library) | 2,842 (torch) | 2.16x |

bfloat16:

| shape (m, k, n) | krn | krn_autotune | krn_library | krn_mps | krn_npu | mlx | mps | mpsgraph | torch | best krn | best other | krn over other |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 x 256 x 256 | 27 | 14 | 72 | - | - | 24 | - | 24 | 26 | 14 (krn_autotune) | 24 (mpsgraph) | 1.68x |
| 512 x 512 x 512 | 73 | 73 | 75 | - | - | 75 | - | 52 | 68 | 73 (krn_autotune) | 52 (mpsgraph) | 0.71x |
| 1024 x 1024 x 1024 | 448 | 449 | 369 | - | - | 380 | - | 369 | 383 | 369 (krn_library) | 369 (mpsgraph) | 1.00x |
| 2048 x 2048 x 2048 | 3,322 | 3,458 | 2,842 | - | - | 2,848 | - | 2,839 | 2,853 | 2,842 (krn_library) | 2,839 (mpsgraph) | 1.00x |
| 4096 x 4096 x 4096 | 26,168 | 25,842 | 22,693 | - | - | 22,551 | - | 22,620 | 22,676 | 22,693 (krn_library) | 22,551 (mlx) | 0.99x |
| 8192 x 8192 x 8192 | 208,930 | 205,370 | 180,961 | - | - | 180,276 | - | 180,902 | 181,544 | 180,961 (krn_library) | 180,276 (mlx) | 1.00x |
| 4096 x 4096 x 256 | 1,746 | 1,916 | 1,464 | - | - | 1,478 | - | 1,462 | 1,480 | 1,464 (krn_library) | 1,462 (mpsgraph) | 1.00x |
| 256 x 4096 x 4096 | 1,749 | 1,884 | 1,464 | - | - | 1,470 | - | 1,462 | 1,479 | 1,464 (krn_library) | 1,462 (mpsgraph) | 1.00x |
| 8192 x 1024 x 1024 | 3,356 | 3,312 | 2,829 | - | - | 2,847 | - | 2,827 | 2,842 | 2,829 (krn_library) | 2,827 (mpsgraph) | 1.00x |

float32:

| shape (m, k, n) | krn | krn_autotune | krn_library | krn_mps | krn_npu | mlx | mps | mpsgraph | torch | best krn | best other | krn over other |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 x 256 x 256 | 25 | 15 | 69 | 69 | - | 24 | 33 | 24 | 28 | 15 (krn_autotune) | 24 (mpsgraph) | 1.63x |
| 512 x 512 x 512 | 75 | 75 | 71 | 65 | - | 79 | 59 | 59 | 74 | 65 (krn_mps) | 59 (mpsgraph) | 0.91x |
| 1024 x 1024 x 1024 | 486 | 486 | 407 | 407 | - | 422 | 406 | 406 | 420 | 407 (krn_mps) | 406 (mps) | 1.00x |
| 2048 x 2048 x 2048 | 3,696 | 3,702 | 3,125 | 3,126 | - | 3,209 | 3,122 | 3,125 | 3,135 | 3,125 (krn_library) | 3,122 (mps) | 1.00x |
| 4096 x 4096 x 4096 | 29,244 | 29,294 | 24,823 | 24,810 | - | 25,462 | 24,786 | 24,807 | 24,879 | 24,810 (krn_mps) | 24,786 (mps) | 1.00x |
| 8192 x 8192 x 8192 | 246,169 | 248,614 | 213,329 | 213,245 | - | 215,854 | 213,342 | 214,135 | 216,755 | 213,245 (krn_mps) | 213,342 (mps) | 1.00x |
| 4096 x 4096 x 256 | 1,946 | 2,103 | 1,617 | 1,616 | - | 1,658 | 1,614 | 1,613 | 1,640 | 1,616 (krn_mps) | 1,613 (mpsgraph) | 1.00x |
| 256 x 4096 x 4096 | 1,928 | 1,932 | 1,590 | 1,590 | - | 1,646 | 1,587 | 1,588 | 1,607 | 1,590 (krn_mps) | 1,587 (mps) | 1.00x |
| 8192 x 1024 x 1024 | 3,718 | 3,720 | 3,138 | 3,186 | - | 3,260 | 3,191 | 3,201 | 3,197 | 3,138 (krn_library) | 3,191 (mps) | 1.02x |

fp8 e4m3 (stored as one byte, the output float32; no competitor has an 8-bit float product on this machine). The
written kernel widens to float16 as it stages. `lib.matmul` widens each operand into a float16 matrix on the device
(a `PerformanceWarning` names the copy) and runs MPS's float16 product into float32, with the two widening kernels
inside the timed call; `final-f8-library.jsonl`:

| shape (m, k, n) | krn | krn_autotune | krn_library | best krn | TFLOP/s |
|---|---:|---:|---:|---:|---:|
| 256 x 256 x 256 | 30 | 18 | 159 | 18 (krn_autotune) | 1.9 |
| 512 x 512 x 512 | 88 | 85 | 176 | 85 (krn_autotune) | 3.2 |
| 1024 x 1024 x 1024 | 555 | 532 | 410 | 410 (krn_library) | 5.2 |
| 2048 x 2048 x 2048 | 4,159 | 3,904 | 2,993 | 2,993 (krn_library) | 5.7 |
| 4096 x 4096 x 4096 | 32,748 | 29,901 | 23,418 | 23,418 (krn_library) | 5.9 |
| 8192 x 8192 x 8192 | 260,415 | 236,438 | 184,742 | 184,742 (krn_library) | 6.0 |
| 4096 x 4096 x 256 | 2,178 | 2,489 | 2,029 | 2,029 (krn_library) | 4.2 |
| 256 x 4096 x 4096 | 2,193 | 2,187 | 1,787 | 1,787 (krn_library) | 4.8 |
| 8192 x 1024 x 1024 | 4,160 | 3,874 | 2,989 | 2,989 (krn_library) | 5.7 |

The route the library took in each cell: float16 MPS at 256 and 512 cubed and the Neural Engine with MPS in every cell
from 1024 cubed (the engine alone at 1024 cubed, a split above it); bfloat16 MPSGraph in every cell; float32 MPS in
every cell; fp8 MPS in every cell, on the widened operands.

What the table says, honestly.
- **It is not the fastest at every size.** Of the 27 floating cells krn is ahead by more than 1% in 11 (float16 in 8,
  and 256 cubed in bfloat16 and float32), level to within 1% in 13, and behind in 3: 512 cubed in every type (0.71
  times in float16 and bfloat16, 0.91 in float32). The ties are the cells where the library's route is the vendor's own
  call (MPS, MPSGraph), which cannot be faster than itself. The loss at 512 cubed is two things: the host call (74
  microseconds of `lib.matmul` against 52 for the raw MPS call; 66 of host time in
  [the study](../15-backends-bindings/apple-study.md#apple-host-cost)) and krn's own kernel, which runs 3.8 TFLOP/s
  there against MPS's 5.2.
- **float16 is where krn is ahead: from 1024 cubed 1.06 to 2.17 times the best competitor**, and the cause is a
  device the competitors do not use: the Neural Engine takes the first rows of the output and MPS the rest, at the
  same time (13.2 TFLOP/s at 4096 cubed against MLX's 6.1; 9.2 against torch's 5.5 at 8192 cubed, where the engine is
  slow and takes 0.375 of the rows). Below 1024 cubed the engine alone is slower than MPS (175 against 86 microseconds
  at 512 cubed, [study](../15-backends-bindings/apple-study.md#apple-npu-built)).
- **At 256 cubed the best krn route is the written kernel with a 32 by 32 block, 1.6 to 1.7 times the best other**
  in every type, and the library's `@` is not that route (74 against 15): the host path costs 66 microseconds a call
  and the kernel launch 15.
- **The written kernel is 13 to 19% behind MPS and MLX from 1024 cubed** in every type (float16 4096 cubed: 26,046
  with the measured schedule, 5.28 TFLOP/s, against 22,561, 6.09; float32: 29,244 against 24,786; float16 1024
  cubed: 452 against 368). The ring, the schedule, the output store, the alignment and the optimizer were each ruled
  out ([study](../15-backends-bindings/apple-study.md#apple-ring-measured)); the cause is not found.
- **bfloat16 and float32 tie MPSGraph, MLX, MPS and torch to within 1%** from 1024 cubed. The library calls the same
  MPS kernels, so the table measures what the call costs: nothing from 1024 cubed up, 12 microseconds at 512 cubed in
  float32 and 23 in bfloat16.
- **fp8 has no rival on this machine, and the library beats the written kernel from 1024 cubed**: `lib.matmul`
  widens both operands into float16 matrices (two copies a call, in the timed time) and multiplies them on MPS, 5.2 to
  6.0 TFLOP/s against the written kernel's 4.0 to 4.7 (4096 cubed: 23.4 against 29.9 ms with the measured schedule).
  The written kernel wins below that (18 and 85 microseconds at 256 and 512 cubed, against 159 and 176), where a
  call's copies and host cost are the product. The written fp8 kernel is 3 to 18% slower than its float16 sibling at
  the same shape (2048 cubed 3.90 against 3.31 ms, 4096 cubed 29.9 against 26.0, 8192 cubed 236 against 230), the cost
  finding 6 attributes to the widening as the tiles stage.
- **Against the morning's baseline** (`baseline.jsonl`, the same script before any change), at 4096 cubed in
  microseconds: the written float16 kernel 29,719 to 26,644 (the converting store), the written bfloat16 kernel 37,926
  to 26,168 (bfloat16 fragments and the same store), `lib.matmul` in float16 22,665 (MPS) to 10,506 (the engine with
  MPS), in bfloat16 no route to 22,693 (MPSGraph, which the library now calls), fp8 unchanged at 32,708 (29,879 with
  the measured schedule). Float32's written kernel did not change (32,567 and 29,244), and its baseline ran in a slower state
  of the machine (its MPS 28,484 against 24,786 now, where float16's MPS did not move: 22,644 and 23,291), so a table
  compares the routes of one run, and the absolute microseconds of two runs can differ by 15%.

### The schedules of the product on the M4 Pro (2026-11-30) {#apple-schedules}
`sweep.py` on the Apple GPU: 7 tiles (32 by 32 to 128 by 128), K steps of 16 and 32, two thread counts of 64 to 256, the
plain loop (the ring is slower, [study](../15-backends-bindings/apple-study.md#apple-ring-measured)), the cells of the
table without fp8 and without 8192 cubed (24 of them), 28 schedules a cell, 672 points, a float32 output, steady kernel
time with no host call
(`evidence/apple-matmul/2026-11-30/schedules.jsonl`). The best block of each cell, and the block of the written kernel
(64 by 64, K step 16, 128 threads) against it:

| type | shape (m, k, n) | best block (rows x columns, K step, threads) | best TFLOP/s | written kernel's 64x64, 16, 128 | gain |
|---|---|---|---:|---:|---:|
| float16 | 256 x 256 x 256 | 32x32, 32, 128 | 2.13 | 1.39 | 1.53x |
| float16 | 512 x 512 x 512 | 64x32, 16, 128 | 3.80 | 3.77 | 1.01x |
| float16 | 1024 x 1024 x 1024 | 64x64, 32, 128 | 4.79 | 4.77 | 1.00x |
| float16 | 4096 x 4096 x 256 | 64x64, 32, 128 | 4.87 | 4.83 | 1.01x |
| float16 | 256 x 4096 x 4096 | 64x64, 32, 128 | 4.89 | 4.86 | 1.01x |
| float16 | 2048 x 2048 x 2048 | 64x32, 16, 64 | 5.22 | 5.13 | 1.02x |
| float16 | 8192 x 1024 x 1024 | 64x32, 16, 64 | 5.17 | 5.08 | 1.02x |
| float16 | 4096 x 4096 x 4096 | 64x32, 16, 64 | 5.30 | 5.18 | 1.02x |
| bfloat16 | 256 x 256 x 256 | 32x32, 32, 128 | 2.18 | 1.39 | 1.57x |
| bfloat16 | 512 x 512 x 512 | 64x32, 16, 128 | 3.84 | 3.80 | 1.01x |
| bfloat16 | 1024 x 1024 x 1024 | 64x64, 16, 128 | 4.83 | 4.83 | 1.00x |
| bfloat16 | 4096 x 4096 x 256 | 64x32, 16, 64 | 4.92 | 4.90 | 1.00x |
| bfloat16 | 256 x 4096 x 4096 | 64x32, 16, 64 | 4.91 | 4.90 | 1.00x |
| bfloat16 | 2048 x 2048 x 2048 | 64x32, 16, 64 | 5.24 | 5.20 | 1.01x |
| bfloat16 | 8192 x 1024 x 1024 | 64x32, 16, 64 | 5.22 | 5.17 | 1.01x |
| bfloat16 | 4096 x 4096 x 4096 | 64x32, 16, 64 | 5.31 | 5.26 | 1.01x |
| float32 | 256 x 256 x 256 | 32x32, 32, 128 | 2.07 | 1.01 | 2.05x |
| float32 | 512 x 512 x 512 | 64x32, 16, 128 | 3.70 | 3.54 | 1.04x |
| float32 | 1024 x 1024 x 1024 | 64x64, 16, 128 | 4.37 | 4.37 | 1.00x |
| float32 | 4096 x 4096 x 256 | 64x64, 16, 128 | 4.41 | 4.41 | 1.00x |
| float32 | 256 x 4096 x 4096 | 64x64, 16, 128 | 4.45 | 4.45 | 1.00x |
| float32 | 2048 x 2048 x 2048 | 64x64, 16, 128 | 4.64 | 4.64 | 1.00x |
| float32 | 8192 x 1024 x 1024 | 64x64, 16, 128 | 4.63 | 4.63 | 1.00x |
| float32 | 4096 x 4096 x 4096 | 64x64, 16, 128 | 4.69 | 4.69 | 1.00x |

- **One block, 64 by 64 with a K step of 16 and 128 threads, is within 2% of the best from 512 cubed up in every type.**
  The only large gain is below it: at 256 cubed a 32 by 32 block is 1.5 to 2 times faster (a 64 by 64 block gives 16
  blocks there, a 32 by 32 block 64). The library's own kernel therefore chooses between those two by the output's
  elements (`lib_ours.schedule_of`: 32 by 32, K step 32 up to 256 by 256 outputs, 64 by 64 above), and `krn_autotune`
  carries both and nine more for problems the sweep did not see.
- **A 64 by 32 block with 64 threads is 1 to 2% better from 2048 cubed** in float16 and bfloat16 and no better than
  the 64 by 64 block in float32; the gap is inside the noise of one session, so the library takes no third schedule.
- **Float32 is 11% below float16** (4.69 against 5.30 TFLOP/s at 4096 cubed): the operands are twice the bytes.
- **The library's own product costs 12 to 64 microseconds a call over the same kernel launched directly** (`lib.matmul`
  pinned to `ours` against a direct launch with the same block, best mean of five batches: 67 against 18 at 256 cubed,
  89 against 77 at 512, 511 against 463 at 1024, 3,434 against 3,369 at 2048). At 256 cubed 27 of the 49 is the empty
  bias tensor the epilogue kernel takes, made on every call (a call that makes it is 45); the rest, and the part that
  stays when the GPU is the bound (48 at 1024 cubed), is not found. On the Apple GPU `@` takes the engine or MPS before
  it, so a user who wants the smallest products fast launches the written kernel.

### `stages` left out, and how far a loop with no product reads ahead (2026-11-30) {#stages-by-elements}
The owner, 2026-11-30: "i think if we leave stages as none, it should be auto by default, no? Where stages is positive
int or None." `pipelined(extent, tile, stages=None)` is now the signature: left out (or None) the compiler chooses,
what `stages=AUTO` did, and a written count is a positive constant; a config field holding None reads the same.
`stages=1` is the plain loop. Every refusal that told the user to write `stages=AUTO` now says to leave it out.

That turned the library's loops that wrote no count (the softmax and scans of `tensor_scan.py`, the products of
`lib_kernels.py` and `tensor_ein.py`) into loops that read ahead, and the old rule (8 steps on any GPU) made the
softmax 2.3 times slower on the M4 Pro. Float32, the library's middle-axis softmax (a 64 by 64 tile a step, 16 KiB)
and cumsum (a 1 by 64 tile, 256 bytes) at each count, microseconds, best mean of five batches
(`krn/krn.py/evidence/sweeps/stages/2026-11-30/`):

| machine | op | shape | 1 | 2 | 4 | 8 | the rule |
|---|---|---|---:|---:|---:|---:|---:|
| RTX 5080 | softmax | 4×2048×1024 | 586 | **421** | 421 | 482 | 421 |
| RTX 5080 | softmax | 16×8192×1024 | 4,439 | **3,933** | 4,018 | 4,680 | 3,937 |
| RTX 5080 | cumsum | 4×2048×1024 | 324 | 344 | 320 | **216** | 211 |
| RTX 5080 | cumsum | 16×8192×1024 | 1,928 | 1,990 | 1,877 | **1,435** | 1,433 |
| RTX 4090 | softmax | 4×2048×1024 | 546 | **450** | 496 | 578 | 450 |
| RTX 4090 | softmax | 16×8192×1024 | 4,124 | **3,855** | 4,204 | 5,200 | 3,862 |
| RTX 4090 | cumsum | 4×2048×1024 | 394 | 409 | 253 | **127** | 127 |
| RTX 4090 | cumsum | 16×8192×1024 | 2,690 | 2,810 | 1,836 | **1,198** | 1,198 |
| M4 Pro | softmax | 4×2048×1024 | **1,374** | 1,864 | 2,060 | 2,774 | 1,370 |
| M4 Pro | softmax | 16×8192×1024 | **14,885** | 21,278 | 25,485 | 33,565 | 14,837 |
| M4 Pro | cumsum | 4×2048×1024 | 625 | **614** | 637 | 620 | 610 |
| M4 Pro | cumsum | 16×8192×1024 | 13,904 | 12,155 | **11,421** | 15,066 | 11,220 to 17,520 |

The last cell's rule compiles the same loop as 4 steps; three runs of it gave 17,520, 11,220 and 15,124 while two more
of `stages=4` gave 11,336 and 11,348, so that size (a gibibyte moved a call) is noisy on the Mac, not slower.

The rule (`IN_FLIGHT` in `compiler/capture.py`): as many steps as keep the bytes a step loads within 32 KiB on an
NVIDIA card, at most 8, and within 16 KiB on an Apple GPU, at most 4; none on a CPU. It takes the best count in every
card cell above, and the cumsum on the RTX 4090 runs 2.2 to 3.1 times faster than one step at a time.

### Next, in order {#product-next}
1. **The matrix instruction that takes fp8, fp6 and fp4 as they are** on sm_120a (PTX ISA 9.5, read 2026-11-30):
   `mma.sync.aligned.m16n8k32.row.col.kind::f8f6f4.f32.<type>.<type>.f32` for e4m3, e5m2, e3m2, e2m3 and e2m1, 32 of
   K an instruction. A is four 32-bit registers of 16 elements (row `g` or `g + 8`, column `4t + (i & 3)` or that
   plus 16, with `g = lane >> 2` and `t = lane % 4`), which is what `ldmatrix.x4` already loads from 16 by 32 bytes.
   B is two registers of 8 elements (row `4t + (i & 3)` or that plus 16, column `g`), which `ldmatrix` loads only
   from a stage stored transposed. A 6-bit element sits in the low 6 bits of its byte, as krn stores it; a 4-bit
   element sits in the central 4 bits, so fp4 needs a shift. The manual leaves the handling of subnormal inputs
   unspecified, so the first step is to measure every code pair against the exact product. It removes the conversion
   on the RTX 5080 and halves the matrix instructions; the RTX 4090 has no such instruction.
   **The block-scaled forms** are native on the same card (owner, 2026-11-30: "I thought the rtx5080 also had matrix
   units for nv4 and mx8 natively"; it has, and krn uses none yet): the same instruction with `.block_scale`
   computes `(A * scale_A) * (B * scale_B) + C` and takes each operand's scales as a 32-bit register with a byte
   and a thread selector. MXFP8, MXFP6 and MXFP4 a byte: `kind::mxf8f6f4`, m16n8k32, `scale_vec::1X`, `ue8m0`
   scales (one scale for 32 of K). MXFP4 packed two a byte: `kind::mxf4`, m16n8k64, `scale_vec::2X`, `ue8m0`.
   NVFP4: `kind::mxf4nvf4`, m16n8k64, `scale_vec::4X`, `ue4m3` scales (one for 16 of K). At 64 of K, A is four
   registers of 8 packed e2m1 each (row `g` or `g + 8`, column `8t + (i & 7)` or that plus 32) and B two registers
   (row `8t + (i & 7)` or that plus 32, column `g`). All need sm_120a and PTX 8.7 (9.1 for `scale_vec::4X` with
   `ue8m0`). Order: the unscaled fp8 form first (one new unit depth, 32), then MXFP8, then the packed fp4 forms.
2. **A converting direct store on the cards**: accumulators that leave into a tensor of another float type convert as
   they are stored, with no product tile in shared memory (finding 8). Built and measured on the Apple GPU
   ([apple-study](../15-backends-bindings/apple-study.md#apple-narrow-output)); a card round enables it by dropping
   one condition of `_direct_consumer` in `il/passes/matrix.py` and measuring the sweep's float16 cells.
3. **The float16 kernel itself**: 96 TFLOPS on the RTX 5080 and 150 on the RTX 4090. The comparison with Triton and
   torch at each type is the leaderboard's (below).
4. **A measured choice in the library**: `lib.matmul` times its bodies once a problem; the schedules of this sweep
   are candidates for its written-kernel body.
