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
that of the smaller shapes). An Apple GPU has no asynchronous copy, so it runs no stages.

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
  fp8, fp6 and fp4 on an NVIDIA card and on the Apple GPU, float32 for bfloat16 on the Apple GPU. The operands convert
  as they are staged, the product is the same product, and `explain()` names the type. RTX 5080, 1024 cubed, 128x128
  tiles: fp8, fp6 and fp4 from 431 to 97 us with no stages. M4 Pro, bfloat16 at 4096 cubed: 35.7 to 29.0 ms.
- **A loop that leaves `stages` out takes no ring for a converted operand**; a written stage count still does.
- **The leaderboard's square product** (`tests/bench/L1_001_square_matmul`): the written version multiplies in the
  stored type and leaves `stages` out (it converted every type to float32 and took no stages), and `_krn_autotune.py` is a
  new row, `krn_autotune`, beside `triton_autotune` and `helion_autotune`: 9 schedules from this sweep, the fastest
  chosen on the problem's own operands before the timed call.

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
2. **A converting direct store**: accumulators that leave into a tensor of another float type convert as they are
   stored, with no product tile in shared memory (finding 8).
3. **The float16 kernel itself**: 96 TFLOPS on the RTX 5080 and 150 on the RTX 4090. The comparison with Triton and
   torch at each type is the leaderboard's (below).
4. **A measured choice in the library**: `lib.matmul` times its bodies once a problem; the schedules of this sweep
   are candidates for its written-kernel body.
