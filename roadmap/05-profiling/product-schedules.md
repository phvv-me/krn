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
6. **A measured choice in the library**: `lib.matmul` times its bodies once a problem; the schedules of this sweep are
   candidates for its written-kernel body.
