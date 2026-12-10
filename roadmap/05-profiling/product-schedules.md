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
`tests/bench/L1_001_square_matmul` at 4096 cubed, steady median in microseconds, kbench, one session a card and an
environment. The output is stored in the input's type (float32 for fp8 and fp4), which the sweep's float32 output is
not. "loose" passes the folder's tolerance and not its agreement bound. Two runs: the first of the day, before the
matrix unit took fp8, fp6 and fp4 as they are (`krn/krn.py/evidence/bench/product-2026-11-30/`), and the last, after the
second round (the block-scaled instruction at both scales 1, the transposing copy and the converting store, with the
native instruction, the byte-type step of 32 and both bounds hoists of the first;
`krn/krn.py/evidence/bench/product-round-two-2026-11-30/`, silo and pedro-cvlab).

| Type | Card | torch | Triton | Triton autotuned | krn library | krn written | krn autotuned | krn written, first run | krn autotuned, first run |
|---|---|---|---|---|---|---|---|---|---|
| float16 | RTX 5080 | 1,208 | 1,320 (loose) | 1,214 (loose) | 1,271 | 1,856 | 1,429 | 1,936 | 1,782 |
| float16 | RTX 4090 | 821 | 842 (loose) | 822 (loose) | 885 | 1,377 | 948 | 1,379 | 1,158 |
| bfloat16 | RTX 5080 | 1,208 | 1,317 | 1,211 | 1,266 | 1,860 | 1,429 | 1,935 | 1,782 |
| bfloat16 | RTX 4090 | 897 | 826 | 817 | 941 | 1,373 | 946 | 1,369 | 1,157 |
| float32 | RTX 5080 | 3,510 | 3,968 | 4,338 | 3,555 | 7,239 | 5,232 | 7,242 | 5,247 |
| float32 | RTX 4090 | 2,423 | 2,657 | 2,925 | 2,464 | 5,129 | 3,712 | over the run's 3 s | 3,728 |
| fp8 e4m3 | RTX 5080 | 389 | 869 | 680 | 451 | 933 | 685 | 2,305 | 2,016 |
| fp8 e4m3 | RTX 4090 | 476 (loose) | 712 (loose) | 517 (loose) | 538 (loose) | 1,212 (loose) | 713 (loose) | 1,660 | 1,562 |
| fp4 e2m1 | RTX 5080 | 4,242 | 3,660 | 2,350 | 1,429 | 960 | 796 | 2,294 | 2,020 |
| fp4 e2m1 | RTX 4090 | 3,013 | 2,382 | 1,650 | 1,035 | 1,845 | 1,453 | 2,041 | 1,871 |

- **The written kernel, before and after.** It converted every type to float32, so its half-type rows ran as the
  float32 row does (7,242 us on the RTX 5080). It now runs float16 in 1,856 (3.9 times faster), and 1,429 with the
  measured schedule.
- **Half types, with the converting store: 1.18 times behind torch on the RTX 5080 and 1.16 on the RTX 4090** at the
  measured schedule (1,429 against 1,208; 948 against 821), where they were 1.46 times behind on each: the float16
  output no longer passes its product tile through shared memory (finding 8), -19% and -21%. The written row, a fixed
  64 by 64 schedule, does not change much (1,856 and 1,377): its tile is the cost. What is left is the kernel itself
  ([the 5080's counters](features-behind.md#triton-profile-5080)).
- **fp8: the autotuned row is level with autotuned Triton on the RTX 5080 (685 against 680) and 1.38 times behind it on
  the RTX 4090 (all loose there); 1.76 and 1.50 times behind torch (389 and 476).** The first run's 2,016 and 1,562 are
  now 685 and 713. The RTX 5080's gain is the instruction's rate (above): 2.9 times in all. torch and the library run
  cuBLASLt's `nvjet` kernel (362 us under ncu, a quarter of krn's instructions); the library row's 451 is that kernel plus
  a transposing copy of B, which took 534 before the staged copy ([features-behind.md](features-behind.md#triton-profile-5080-found)).
- **fp4 and the other narrow types: krn is the fastest cell on the RTX 5080 and the RTX 4090's second.** The written
  kernel takes the native instruction for e2m1 on the RTX 5080 (960 us, 796 autotuned, against the library's 1,429,
  autotuned Triton's 2,350 and torch's 4,242: 1.8 times the next row). On the RTX 4090, which has no such instruction,
  the float16 route is 1,845 written and 1,453 autotuned, 12% ahead of autotuned Triton (1,650) and 1.4 times behind the
  library (1,035).
- **float32: 1.5 times behind torch**, with no matrix unit to use; the register route is what krn has.
- With the native instruction krn wins the fp4 cell on the RTX 5080 (autotuned 796 against the library's 1,429 and
  every other row behind it). The fp8 cells are cuBLAS's: torch's 389 us is the cuBLASLt kernel, the reference a
  product is matched against ([#board-product-oracle](board-campaigns.md#board-product-oracle)), against krn's 451
  (library) and 685 (autotuned).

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
  new row, `krn_autotune`, beside `triton_autotune` and `helion_autotune`: 13 schedules from the sweeps (two of them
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
type); **krn_autotune** is the best of its schedules (11 when this was measured, 13 since the card rounds added two) chosen on the cell's operands; **krn_library** is `lib.matmul(a, b)`
after its contest (the route it took is below); **krn_mps** and **krn_npu** are the library pinned to MPS and to the
Neural Engine (which shares the output rows with MPS, [study](../15-backends-bindings/apple-study.md#apple-npu-built)).
The competitors are **MLX** (its steel GEMM), **MPS** (`MPSMatrixMultiplication` called directly, with the same buffers),
**MPSGraph** (a compiled graph executable) and **torch** (`torch.matmul` on `mps`). A dash is a route that refuses the
cell by name (MPS has no bfloat16 or 8-bit product, the engine multiplies in float16 and starts at 1024 cubed). The
last three columns are krn's fastest route, the fastest competitor and the second over the first (below 1 krn is
behind).

A later M4 Pro FP16 sweep checked 18 square and rectangular shapes with the same resident inputs.
In sustained runs the shared 4,096-square product gave 2.11× and 2.22× against MLX. At 1,024 square
the selected split won one sustained run and lost the other. The attention-block experiment
measures which projection gains survive synchronization and the downstream GPU operations.
[Shape sweep and end-to-end comparison](../../evidence/bench/leaderboard/m4-attention-width/results.md)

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
- **It is not the fastest at every size.** Of the 27 floating cells krn wins (its best correct row is the fastest) 10
  (float16 in 8, and 256 cubed in bfloat16 and float32), ties 14 and loses 3: 512 cubed in every type (0.71 times in
  float16 and bfloat16, 0.91 in float32). A tie is a best row equal to the best competitor within 2%, which is above
  the run-to-run noise measured on this table: the competitors' own rows, whose code did not change, differ between
  the baseline session and the final one by a median 1.2% (75th percentile 5.8%, 90th 9.9%, largest 15.2%, 99 rows).
  The counts are the same at every bound from 2% to 5.8% and 11, 13 and 3 at 1.2%. The ties are the cells where the
  library's route is the vendor's own call (MPS, MPSGraph), which cannot be faster than itself. The loss at 512 cubed is two things: the host call (74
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
- **bfloat16 and float32 tie MPSGraph, MLX, MPS and torch** (equal within 2% in all 12 cells from 1024 cubed). The library calls the same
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

### The same table after the General bodies and plans (2026-11-30) {#apple-matmul-plans}
The same script and protocol (`apple_table.py`, evidence `krn/krn.py/evidence/apple-matmul/2026-11-30-plans/`) with a
new route, **krn_plan**: `lib.plan_matmul(a, b)`, the body chosen by timing each body's prepared run and what a body
builds on every call built once (`apple-study.md#apple-host-cost`). `krn_library` is `lib.matmul(a, b)` as a call, which
is now the General of `apple.md#apple-general-tools`. Microseconds, krn's best route, the best competitor and the second
over the first:

| shape (m, k, n) | float16 | bfloat16 | float32 |
|---|---|---|---|
| 256 x 256 x 256 | 16 (written, tuned); 24 (MLX); 1.56x | 16 (written, tuned); 23 (MLX); 1.47x | 14 (written, tuned); 24 (MLX); 1.79x |
| 512 x 512 x 512 | 53 (plan, MPS); 52 (MPS); 0.98x | 52 (plan, MPSGraph); 52 (MPSGraph); 1.00x | 59 (plan, MPS); 59 (MPSGraph); 1.00x |
| 1024 x 1024 x 1024 | 299 (plan, engine); 368 (MPS); 1.23x | 368 (plan); 368 (MPSGraph); 1.00x | 402 (plan, MPS); 407 (MPS); 1.01x |
| 2048 x 2048 x 2048 | 1,300 (engine and MPS); 2,837 (MPS); 2.18x | 2,839 (plan); 2,841 (MPSGraph); 1.00x | 3,236 (call); 3,317 (MPS); 1.03x |
| 4096 x 4096 x 4096 | 10,305 (plan); 22,541 (MLX); 2.19x | 23,081 (call); 22,572 (MLX); 0.98x | 27,775 (plan); 27,900 (MPS); 1.00x |
| 8192 x 8192 x 8192 | 109,339 (call); 187,134 (torch); 1.71x | 193,897 (call); 185,285 (MLX); 0.96x | 217,807 (MPS); 216,791 (MPS); 1.00x |
| 4096 x 4096 x 256 | 1,103 (plan); 1,462 (MPS); 1.33x | 1,462 (plan); 1,461 (MPSGraph); 1.00x | 1,614 (plan); 1,618 (MPS); 1.00x |
| 256 x 4096 x 4096 | 932 (plan); 1,462 (MPS); 1.57x | 1,464 (call); 1,462 (MPSGraph); 1.00x | 1,585 (plan); 1,586 (MPSGraph); 1.00x |
| 8192 x 1024 x 1024 | 1,297 (engine and MPS); 2,828 (MPS); 2.18x | 2,827 (plan); 2,827 (MPSGraph); 1.00x | 3,124 (plan); 3,124 (MPS); 1.00x |

- **The 512 cubed loss of the first table is closed**: 0.71 to 0.98 in float16 (MPS 52, the plan 53), 0.71 to 1.00 in
  bfloat16 and 0.91 to 1.00 in float32. The plan is the vendor's own call with nothing else done, so it can tie it and
  not pass it; the written kernel, 3.8 TFLOP/s there against MPS's 5.2, cannot.
- **At 256 cubed the best krn route is the kernel launched directly** (14 to 16 microseconds, 1.5 to 1.8 times the best
  competitor), and the plan of the product is that kernel's launch: 21 in this run, 15 to 18 when the machine was quiet.
  A call of `@` takes 54 to 56.
- **1024 cubed float16 is 1.23 times MPS** (the plan on the engine, 299 against 368), where the first table's `@` was 1.06.
- **The bfloat16 cells at 4096 and 8192 cubed are 2 and 4% behind MLX**: krn calls MPSGraph there, which MLX's kernel beats
  by that much, and no krn body is faster. float32 ties MPS in every cell from 512 cubed.
- fp8 as a call, with the two widening copies inside the time, is 1.9 to 4.4 milliseconds at the skinny shapes and
  varies by run (2.0 and 4.4 at 4096 by 4096 by 256 in two runs); the large cells are 3.1 (2048³), 23.7 (4096³) and 188.7
  (8192³) milliseconds, as before. A plan refuses fp8, which needs a conversion.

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
  carries both and eleven more for problems the sweep did not see.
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

### The first rows on a GH200 (2026-11-30) {#product-gh200}
Miyabi-G, sm_90a, `L1_001_square_matmul` with `krn,krn_library` only (the `bench` environment is declared for
linux-64, so no competitor runs on the aarch64 host yet), PBS job 4336927 on `debug-g`, rows under
`krn/krn.py/evidence/bench/miyabi1/gh200-krn/` in the lake. Medians in microseconds:

| type | krn, kb | library, kb | krn, small | library, small |
|---|---:|---:|---:|---:|
| float16 | 1,793 | 341 | 16.4 | 102 |
| bfloat16 | 1,803 | 316 | 16.3 | 100 |
| float32 | 6,603 | 2,798 | 20.8 | 106 |
| fp8 e4m3 | 2,212 | 312 (loose) | 18.7 | no cuBLASLt algorithm |
| fp4 e2m1 | 2,630 | 380 | 19.7 | 218 |

At the large size krn's written kernel is 5 to 7 times behind cuBLAS, which runs float16 at about 400 TFLOP/s on
Hopper's warpgroup instructions (`wgmma`) fed by the bulk tensor copy (TMA). krn's NVIDIA product is `mma.sync` fed by
`cp.async`, the Ampere form, so on sm_90a the route that matters is a `wgmma` product with TMA staging (the
`BULK_COPY` feature that `WarpSpecialized` already names). Not profiled yet. The library has no fp8 algorithm at the
small size, and krn's own library kernel takes no fp8, so that cell fails.

### The matrix instruction that takes them as they are (2026-11-30) {#product-native}
The first item of the plan above, built. (The numbers of this section are the first round's; the second round found that `kind::f8f6f4` runs at half the rate of the block-scaled form, which a pair with a byte of e4m3 or e5m2 now takes with both scales 1: 674 us on the RTX 5080 at 4096 cubed, [below](#product-round-two).) A product of e4m3 and e5m2 tiles, alone or paired, takes `mma.sync.aligned.m16n8k32`
from sm_89, and every pairing of e4m3, e5m2, e3m2, e2m3 and e2m1 takes it with `kind::f8f6f4` on sm_120a and sm_121a
(PTX 8.7), on the bytes as stored: no conversion, 32 of K an instruction. The target facts declare each pair and its
instruction (`Target.matrix_depth`, `matrix_instruction`; `krn.facts.targets`), the matrix pass takes the pair's depth, and
`explain()` names the instruction in the row `instruction of the dot`. The float16 route (`Dtype.holds`) stays for a K
step that is not a multiple of 32, for a right operand whose columns are not a multiple of 16 on sm_120a, and for the
types a target lacks (fp6 and fp4 on the RTX 4090).

What was measured on raw PTX before any compiler change (`mma_probe.py`, one warp, registers from memory, every finite
code of each type against the float64 product of the decoded values): the fragment layouts of this page's earlier note
are right on both cards, and the sums are exact to float32 on sm_120a for all 25 pairings (subnormal codes included, so
the manual's silence on them costs nothing); on sm_89 the 4 fp8 pairings give the right products with the accumulation
below. A 6-bit code sits in the low 6 bits of its byte, as krn stores it; an e2m1 code
sits in bits 5 to 2, so the printer moves it up by 2 and clears the rest (`and 0x3C3C3C3C`) for each register of such an
operand. The B fragment of bytes from a stage held as (k, n) is `ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8` on
sm_120a (it reads 16 columns from a 16-byte boundary, so the odd 8-column block reads from the boundary before it and
takes the second half) and four byte loads and a `prmt` a register on sm_89, which has no such load.

**The RTX 4090's fp8 instruction does not keep every bit.** Adding a second product 2^-j to a product of 1, in one
instruction or onto an accumulator of 1, is exact to j = 13 and loses the term from j = 14 (`accum_probe.py`, 2026-11-30):
a sum keeps 13 bits below its largest addend. The RTX 5080's `kind::f8f6f4` kept every bit it was tried to (j = 18). A
float16 product on the same card keeps float32's. The 4090's native fp8 product is therefore a different arithmetic from
the float16 route it replaces: over uniform operands in (-1, 1) the sweep's error against the float64 product, as a
share of the largest output, is 1.5e-3 at 1024 cubed and 4.5e-3 at 4096 cubed on the RTX 4090, and under 1e-6 on the
RTX 5080 and through the float16 route. torch's `_scaled_mm` and Triton's `tl.dot` run the same instruction, and the
leaderboard marks all three "loose". It is recorded as `Opaque.MMA_FP8` in `facts.opacity` (`accumulate.fp8.mma`,
recovered), and the integration test takes a looser tolerance on a target that has the entry.

Steady microseconds the best schedule of the narrow sweep takes
(`krn/krn.py/evidence/sweeps/product-narrow/2026-11-30/`, 1,920 points, `sweep.py --narrow`; `native` is the product
written in its stored type, `half` the same with `.to(T.f16)` on both operands; every result within 5e-3 of the float64
product on the RTX 5080, and within 3e-2 on the RTX 4090, whose native rows carry its accumulation):

| Card | Type | 1024 cubed, native | 1024 cubed, half | 4096 cubed, native | 4096 cubed, half | TFLOPS native | Best native schedule (tile, K step, stages, threads) |
|---|---|---|---|---|---|---|---|
| RTX 5080 | e4m3 | 20.0 | 60.6 | 812 | 2,103 | 169 | 128x64, 32, 2, 128 |
| RTX 5080 | e5m2 | 20.1 | 60.9 | 810 | 2,106 | 170 | 128x64, 32, 2, 128 |
| RTX 5080 | e3m2 | 20.1 | 60.8 | 805 | 2,102 | 171 | 128x64, 32, 2, 128 |
| RTX 5080 | e2m3 | 20.1 | 60.8 | 803 | 2,102 | 171 | 128x64, 32, 2, 128 |
| RTX 5080 | e2m1 | 22.2 | 60.9 | 808 | 2,098 | 170 | 128x128, 32, 2, 128 |
| RTX 4090 | e4m3 | 26.5 | 42.6 | 714 | 1,624 | 193 | 128x128, 32, 3, 128 |
| RTX 4090 | e5m2 | 26.3 | 40.7 | 714 | 1,624 | 193 | 128x128, 32, 3, 128 |
| RTX 4090 | e2m1 | 53 | 53 | 1,919 | 1,921 | 72 | the float16 route (no such instruction on sm_89), as fp6 |

- **3.0 and 2.6 times the float16 route on the RTX 5080 (1024 and 4096 cubed), 1.6 and 2.3 on the RTX 4090.** Against a
  stored float16 product the same card takes 1,426 us (RTX 5080) and 915 (RTX 4090): fp8 is 1.76 and 1.28 times faster.
- **Every type takes the same time on the RTX 5080** (803 to 812 us at 4096 cubed, five types, three of them 6 or 4
  bits): a cost per element and not per byte, so the kernel is bound by its instructions and its shared-memory reads, and
  not by the bytes it moves. The ring pays now: the stored bytes go straight to the instruction, so AUTO's rule for a
  converted operand does not apply, and the best schedule of every native cell has a direct ring (2 stages on the
  RTX 5080, 3 on the RTX 4090).
- **The ring is what makes the native route pay, and what the converting route cannot use.** Best schedule at 4096
  cubed, with no ring against with one, native: 1,439 and 812 us for e4m3 on the RTX 5080 (1.77 times), 1,420 and 714 on the
  RTX 4090 (1.99 times); the float16 route: 2,103 and 2,633 on the RTX 5080 (the ring is 1.25 times slower) and 1,679 and
  1,624 on the RTX 4090 (level). At 1024 cubed the ring takes native from 31.9 to 20.0 us (e4m3, RTX 5080) and from 35.6
  to 26.5 (RTX 4090) and does nothing for the half route (61.0 and 60.6; 42.6 and 49.5).
- **The schedule differs from float16's:** 128x64 tiles on the RTX 5080 (128x128 for float16), a K step of 32 or 64, and
  128 threads. A step of 16 cannot take the instruction, so the leaderboard's written product steps 32 deep for a byte
  type (`tests/bench/L1_001_square_matmul/_krn.py`).
- **The RTX 4090's counters at 128x128, 32 of K, 3 stages** (`nsight.counters`, 2026-11-30): 752 us, 167 M instructions,
  255 registers and 2 blocks a multiprocessor, the shared-memory pipe the largest stall (`mio_throttle` 3.42 warps a
  cycle, the matrix pipe 2.02) and the L1 and shared-memory throughput at 76%. The B operand there is read a byte at a
  time (`ld.shared.u8` and a pack, 8 loads a fragment); staging B transposed so that `ldmatrix` can read it, through
  byte stores of the tile, measured 14% slower at 3 stages (813 against 713 us) and twice as slow with no stages
  (1,669), so it was not kept. An in-register 4 by 4 byte transpose before the store is the form that would pay.

### A product of block-scaled operands (2026-11-30) {#product-scaled}
The second item of the plan, for codes one to a byte. `acc += a[rows, ks].scaled(sa[rows, runs]) @ w[cols, ks].scaled(sw[cols, runs]).transpose()`
multiplies `(a * sa) @ (w * sw)` in one instruction, `mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.<a>.<b>.f32.ue8m0`
(sm_120a, sm_121a): `a` is (m, k) codes of any of the five types, `w` the (n, k) weights that a quantized layer stores K
contiguous, and `sa`, `sw` their (m, k / 32) and (n, k / 32) e8m0 scales, one for each 32 of k, a scale to each row of
`a` and each row of `w`. `Tile.scaled` makes the tile of codes with scales (IL `tile.scaled`); the matrix pass takes a dot
whose operands are such tiles apart: it stages the codes and the scales, loads the weights straight with `ldmatrix.x2` (an
(n, k) stage is the B fragment's own order, so no transposition), one scale register a lane, and multiplies in blocks of
32 of k. A card without the instruction, runs of k other than 32, a shape the unit does not tile, or one operand scaled
beside a plain one is refused by name (`TargetError`, `explain()` names the instruction otherwise).

Verified on raw PTX first (`scale_probe.py`, `scale_map.py`, one warp, random codes and random scale bytes against the
float64 product, every form exact): the scale operands are one 32-bit register a lane, read from byte 0 with selectors
`{0, 0}`; lane `4g` supplies the scale of row `g` of A and lane `4g + 1` that of row `g + 8` (lanes `4g + 2` and `4g + 3`
are not read), and lane `4c` supplies column `c` of B. `scale_vec::2X` (`kind::mxf4`, ue8m0) and `::4X`
(`kind::mxf4nvf4`, ue4m3 NVFP4) take byte `j` of the register for the run `j` of 32 or 16 of k. Their fragments are the
packed ones: A is four registers of 8 e2m1 codes, two to a byte, low nibble first (row `g` or `g + 8`, k from `8t` or
`8t + 32`), B two registers (column `g`, k from `8t` or `8t + 32`); `ldmatrix.x4` reads A from a row of 32 bytes as it does
for 16 of k, and `ldmatrix.x2` reads B from the (n, k / 2) stage. All four forms compile and run on the RTX 5080 with
`bid = tid = 0`.

Exact against the float64 product for all five types and the mixed pairs, 128 to 256 rows, k up to 384 and tile steps of
32 and 64 (`tests/integration/test_scaled_tile_product.py`, 2026-11-30). 4096 cubed, MXFP8, RTX 5080: 975 us (141 TFLOPS)
at 128x128 tiles, a K step of 128 and 128 threads (256 threads 1,458, a step of 64 1,410), against 674 us for the same codes
unscaled with the ring (205 TFLOPS; 811 at the time of the first measurement here, before the instruction's rate was
found). The scaled product has no ring (it stages its codes and its scales each step between two barriers); one was built
and is slower, 1,152 us ([the second round](#product-round-two)). It is 2.2 times faster than the float16 route of
unscaled codes (2,103 us) and does what that route cannot, a scale for each run of k.

**What waits: the packed forms.** NVFP4 and packed MXFP4 read two codes to a byte along k, so their operands are tiles of
bytes holding pairs, and krn's tile of `f4e2m1x2` widens its loads to one code a byte. The instructions and the layouts
are measured (above), so the work left is the tile: a `(rows, k / 2)` tile of bytes the `scaled` operand reads as pairs,
and a packed global tensor read as bytes by a `cp.async` ring. NVFP4's scale is `ue4m3` (no `T` type yet) and its block is 16.

### What the same day's second round built (2026-11-30) {#product-round-two}
The owner asked for the recommendations of the report above, in order. Each is measured against the board and with the
counters of [features-behind.md](features-behind.md#triton-profile-5080-found).

1. **A transposing copy.** A tile read along an axis of its tensor other than the last, and stored along the last of the
   result's, sent each lane to a line of memory of its own. The layout class of each launch tensor, which already keys the
   specialization, now reaches the IL (`Context.units`), and the tiles pass keeps such a load in shared memory (written
   along the tensor's own axis order, read along the store's, each row one element longer so the reading lanes meet
   different banks), for a tile of at most 16 KiB where the block has lanes that coalesce. The library's matrix copy takes
   its tile as ints (64 by 64 up to 2 bytes an element, 32 by 64 above): its 16 by 16 was slow for a plain copy too.

   | 4096 by 4096, steady us | RTX 5080 before | RTX 5080 after | RTX 4090 after |
   |---|---|---|---|
   | bytes, transposed | 113 (172 cold) | 29 | 25 (121 cold before) |
   | float16, transposed | 133 | 41 | 69 (DRAM writes) |
   | float32, transposed | 216 | 166 (the memory's rate) | 153 |
   | bytes, plain copy | 73 | 10 | |
   | float16, plain copy | 79 | 18 | |

   The library's fp8 row of the board: 534 to 453 us on the RTX 5080 (the cuBLASLt kernel is 362 of it; torch's own
   transposition is 21 us against krn's 45 cold under ncu). Exact on both cards and the M4 Pro for five element types and
   ragged shapes (`test_tensor_copy.py`).
2. **The gap to Triton.** Found, and mostly closed for fp8, by the instruction's rate (above and in
   [features-behind.md](features-behind.md#triton-profile-5080-found)): a pair with a byte of e4m3 or e5m2 on a consumer
   Blackwell takes the block-scaled instruction with both scales 1.

   | Best of five schedules, 4096 cubed, steady us | before | now | TFLOPS now |
   |---|---|---|---|
   | RTX 5080, e4m3 | 788 | 674 | 204 |
   | RTX 5080, e5m2 | 786 | 674 | 204 |
   | RTX 5080, e3m2, e2m3 (6-bit pairs) | 787 | 787 | 175 |
   | RTX 5080, e2m1 (4-bit pair) | 760 | 760 | 181 |
   | RTX 4090, e4m3 | 705 | 707 | 194 |
   | RTX 4090, e2m1 (float16 route) | 1,928 | 1,929 | 71 |

   The float16 product on the RTX 5080 is at 98.6 TFLOPS against Triton's 112 and cuBLASLt's 114 (the instruction can do
   122): the stall profile puts it on the matrix pipe's wait (52% of the samples), the dependent-instruction waits (20%)
   and the shared-memory pipe (10%, the `ldmatrix` conflicts); a swizzle would take at most 3%, and nothing else measured
   moves it.
3. **A converting direct store.** Accumulators that leave through a cast to float16 or bfloat16 are converted by the
   store of the fragments (`nv.mma_store_c`), with no tile of float32 in shared memory, no barrier and no second copy;
   `explain()` says "converted to f16 as they are stored". Exact against the rounded float32 product at whole tiles and
   ragged edges on both cards. RTX 5080, the board's autotuned float16 and bfloat16: 1,761 to 1,429 and 1,751 to 1,428 us
   (-19%), 1.18 times torch's 1,209 where it was 1.46.
4. **The packed forms and a ring for the scaled product.** Measured, not built. The packed instructions (`kind::mxf4`,
   `kind::mxf4nvf4`) run at 970 TFLOPS raw, twice the byte form; they need a tile of packed bytes (two codes a byte, which
   the board's fp4 inputs are not: they are one code a byte) with its loads, stage and fragment layouts, which the raw
   probes of the first round settled but no code reads. The ring for the block-scaled product was built, exact at 512 and
   4096 cubed, and is slower than the plain loop (1,152 against 975 us at 128x128 and 128 of K: two stages of the codes and
   the scales double the block's shared memory and halve the blocks a multiprocessor holds; a K step of 64 has 2 scale
   bytes a row, under a `cp.async`), so it was taken out again (`triton-profile/scaled_ring.patch`).
5. **Mixed narrow pairs on the float16 route.** A pair of different narrow floats a card has no instruction for (e5m2 by
   e2m1 on the RTX 4090) converts both to float16 where the unit multiplies float16, and takes its instruction; exact on
   both cards (`test_tensor_core_shapes.py`).
6. **A paired-K B stage.** Not built: the adjacent B pair faked gains nothing at the doubled rate (697 against 673 us).

### Next, in order {#product-next}
1. **The packed block-scaled forms**: a tile of packed bytes (two codes a byte), then `kind::mxf4` and `kind::mxf4nvf4` with
   the scales of 2 and 4 runs a register; 970 TFLOPS of raw instructions against the byte form's 485.
2. **32-bit index arithmetic**, keyed by the size class of the launch (every tensor under 2^31 elements): fp8 -2.3 to -7.8%
   at 128x128 and 128x64 tiles, float16 -0.5% (faked, [features-behind.md](features-behind.md#triton-profile-5080-found)).
3. **A pair of 6 or 4-bit codes at the byte rate**: both run at 244 in either instruction form, and fp8 runs at 485, so
   converting them to e4m3 as they are staged (every value of them is one) could take the doubled rate, at the price of
   the conversion; unmeasured.
4. **Tensor-map copies** feeding `mma.sync` on sm_120: cuBLASLt's fp8 kernel (362 us, 38 M instructions) uses them and
   krn's (674 us, 154 M) has none; whether they are the cause is unmeasured. With them an XOR-swizzled shared layout
   (at most 3% of float16).
5. **A vector staged transposing copy**: global loads of 16 bytes along the source's axis, so that the copy takes the 21 us
   of torch's instead of 29 to 45.
6. **A measured choice in the library**: built on the Apple GPU, where the host `@` is one `General` that times its bodies once
   a problem class and `lib.plan_matmul` times their prepared runs ([apple.md](../15-backends-bindings/apple.md#apple-general-tools)); on the cards `lib.matmul` still times its candidates through the dispatcher, and the schedules of this sweep are candidates for its written-kernel body.
7. **The converting store on both**: accumulators that leave into a float16 or bfloat16 tensor convert as they are stored on an NVIDIA card (`nv.mma_store_c`) and, on the Apple GPU, through the group's scratch block ([apple-study](../15-backends-bindings/apple-study.md#apple-narrow-output)); one `converting_store` fact of the matrix pass allows both.
