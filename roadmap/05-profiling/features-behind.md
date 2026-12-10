# What krn lacks against MLX and CUDA

Asked by the owner on 2026-11-29: "Let's make a list of all features that might be behind and have a subagent study mlx
and cuda to list at least 25 things we need to bring to krn. Consider online tutorials as well." The list below is
that study, 42 items, checked against krn's source by grep and against the leaderboard's open cells
([board-campaigns.md](board-campaigns.md#board-6)). An item marked *read* was checked in krn's code or measured; one
marked *unread* rests on the study's knowledge of the vendor's documents and is checked before it is built. Effort is
S (days), M (a week or two) or L (longer).

## Rule for this page

A cause is written here only after a profiler or the kept device code showed it (owner, 2026-11-29: "Can't you use a
debugger or profiler to understand precisely what is happening?"). The tools are in the `krn` skill, rules 22 to 24:
`cProfile`, the kept PTX or AIR, `explain()`, a trivial stand-in, and Nsight Compute on silo
(`/opt/nvidia/nsight-compute/2026.4.0/ncu --section SpeedOfLight --section MemoryWorkloadAnalysis --section WarpStateStats`).

## Built

| # | Feature | What changed | Measured |
|---|---|---|---|
| 2 | A staged ring with no barrier where each thread reads only what it copied | `pipelined(..., stages=n)` over tiles that feed no matrix product keeps the ring in each thread's registers: `n` steps a pass, every tile of the pass loaded before any is read (`Capture.in_flight`, `HeldLoad`, the `ahead` attribute of `tile.load`). No shared memory, no barrier, no copy instruction. `stages=AUTO` takes 8 | RTX 5080, 128 steps of an 8 by 8 tile: 26.4 us before; 10.1 with no stages, 6.5 at 2, 8.4 at 3, 6.6 at 4, 4.5 at 8. M1's timed call (3 stages) is 2.0 times torch's 4.1 us, from 6.5 times |
| 1 | Asynchronous copies ahead of a product (2026-11-30) | `pipelined(..., stages=n)` over a matrix product: the product's operand stages are a ring of `n` slots, and each step queues `cp.async` copies of the step `n - 1` ahead straight from global to shared memory, multiplies from its own slot while they travel, then waits for the next group and synchronizes the block once (`_Ring` in the matrix pass, `async_store` in the tiles pass). The capture only carries the count. `stages=AUTO` takes 2; a count that does not fit shared memory is refused by name and AUTO takes fewer. Operands converted on the way (fp8 computed in float16) keep the ring in their stored type: the copies stay asynchronous and each step converts its own slot into the product's ordinary stage (`_Ring.late`) | See the tables below |
| 2b | Reading ahead on every device (2026-11-30) | A staged loop with no product reads ahead in registers on any target; AUTO does so on GPUs and not on CPUs | M4 Pro GPU: 28.2 to 17.7 us at 256 rows, 440 to 347 at 8,192 rows (8 ahead). CPU: 470 to 540 us small, 1,088 to 915 large |
| - | One body a class of device for a host function | `krn.lib.general.General`: `.on(condition)` bodies call `krn.lang.<vendor>.<library>`, the first call of a problem times the bodies that take it | An Apple GPU now measures MPSGraph against krn's own kernel for a convolution, a reduction and a scan; the cells are not re-timed yet |

### The ring of a product, measured (2026-11-30)

A tiled product `acc += a[rows, ks] @ b[ks, cols]` in 128 by 128 tiles, 32 of K a step, steady time a call:

| Card, type, size | No stages | Staged before (`519692d`) | 2 stages | 3 stages | 4 stages |
|---|---|---|---|---|---|
| RTX 5080, float16, 1024 cubed | 92.0 us | 119.7 us | 49.8 us | 51.1 us | 49.6 us |
| RTX 5080, bfloat16, 1024 cubed | 91.8 us | | 49.8 us | 51.1 us | 49.5 us |
| RTX 5080, float16, 4096 cubed | 2,849 us | | 1,617 us | 2,497 us | 2,414 us |
| RTX 4090, float16, 4096 cubed | 1,820 us | | 970 us | 1,690 us | 1,627 us |
| RTX 5080, float32 (register route, 512 threads), 1024 cubed | 150.7 us | | 141.2 us | 142.9 us | refused: 131,072 bytes |
| RTX 5080, fp8 computed in float16, 1024 cubed, ring in float16 (plain copies) | 96.0 us | | 95.2 us | 95.8 us | |
| RTX 5080, fp8 computed in float16, 1024 cubed, ring in the stored type | 96.3 us | | 81.1 us | 82.2 us | |
| RTX 5080, fp8 computed in float16, 4096 cubed, ring in the stored type | 2,994 us | | 2,710 us | 2,737 us | |
| RTX 4090, fp8 computed in float16, 4096 cubed, ring in the stored type | 1,901 us | | 1,652 us | 1,656 us | |

By tile shape on the RTX 4090 (float16, 2048 cubed, no stages against AUTO): tile 16 step 8, 3,735 to 3,118 us; 16
and 16, 5,244 to 3,017; 32 and 16, 347 to 387 (the one loss); 64 and 16, 243 to 176; 64 and 32, 262 to 203; 128 and
32, 213 to 138; 128 and 64, 232 to 198.

What the profiler says (`nsight.counters`, RTX 5080, 4096 cubed, one launch):

| | Instructions | Warps stalled a cycle, by reason | Registers a thread | Occupancy |
|---|---|---|---|---|
| No stages | 278 M | global loads 5.96, matrix pipe 3.45, wait 2.75, shared 1.37 | 207 | 16.6% |
| 2 stages | 178 M | matrix pipe 6.04, wait 3.18, shared 1.73, global loads 0.49 | 196 | 16.6% |
| 4 stages | 179 M | matrix pipe 3.51, wait 3.13, shared 2.55 | 196 | 8.3% |

- The ring removes the wait on global memory (5.96 to 0.49 warps a cycle) and 36% of the instructions; the staged
  kernel is bound by the matrix unit's pipe.
- Each stage costs shared memory: at 4 stages one block fits a multiprocessor where 2 did, which is why 3 and 4
  stages are slower at 4096 cubed and AUTO takes 2.
- 196 registers a thread hold 2 blocks a multiprocessor (17% occupancy). 256 threads a block change little (1,568
  against 1,617 us), so occupancy is not the limit; the share of matrix instructions is (64 of about 340 a warp a
  step). Cutting the address arithmetic and guards around them is the next lever for this kernel, which at 85
  TFLOPS is 2 times behind Triton's fp8 row and 4 times behind cuBLAS.
- Operands converted on the way (fp8 computed in float16). With the ring in float16 the copies had to convert, so
  they were plain loads and stores, and the profiler showed the same wait on global memory with and without stages
  (RTX 4090, 4096 cubed: 2.93 against 3.13 stalled warps a cycle; 1,901 against 1,836 us, and 3,361 at 3 stages).
  The ring now holds the stored type, so the copies are asynchronous, and each step converts its slot into the
  product's stage: 1,901 to 1,652 us at 2 stages and 1,656 at 3; fp8 e5m2 at 512 cubed 51.1 to 46.7; RTX 5080,
  2,994 to 2,710 at 4096 cubed and 96.3 to 81.1 at 1024 cubed. The wait on global memory falls to 0.30 (0.18 on
  the RTX 5080, from 3.76) and the kernel is now bound by shared memory (3.76 stalled warps a cycle on both
  cards): the conversion reads one byte and writes one float16 at a time, 409 M instructions against 173 M for
  stored float16.
  **Corrected the same day by the sweep** ([product-schedules.md](product-schedules.md)): those were one schedule
  (128x128 tiles, 32 of K, 128 threads). Over the grid a converted type's ring is slower than no stages at the best
  schedule in 10 of 12 cells, so AUTO takes no ring for a converted operand. The lever is the matrix instruction
  that takes fp8, fp6 and fp4 as they are on sm_120a (`kind::f8f6f4`), first item of that page.
- fp4, packed or one a byte, takes the same path as fp8 (a load widens it); an earlier line of this page said the
  old printer ran it, which was wrong (read from `explain()` on 2026-11-30).
- Double stored and computed in float16 needs 147,456 shared bytes at 2 stages of 128 by 32 tiles, so an explicit
  count is refused by name and AUTO runs the plain loop.
- A float32 product in tiles this large takes the fold route, which keeps no operand stage, so it has no ring
  (`explain()` says so); on the register route the ring gives 6%, since that product is bound by its arithmetic.
- On an Apple GPU the product gains nothing from reading its operands straight from device memory (0.49 ms staged
  against 0.53 at float16, 1024 cubed), and there is no asynchronous copy, so a product's stages stay refused by
  name there and AUTO takes none.

## Found while building, open

- **Small refusals met on the way** (2026-11-30): a bare `Matrix` annotation with no element type fails with
  "<class 'int'> has no lowering in this slice"; module constants assigned by tuple unpacking (`BM, BN = 128, 128`)
  are an undefined name in a kernel; a module constant that is not a number literal is refused by name (that one
  has a clear message).
- **The staged ring was never asynchronous** (*read*: kept PTX). Before 2026-11-29 a three-stage ring was a load, a
  store to shared memory, a `bar.sync` and a load back, each step; the PTX held no `cp.async`. For a product it was
  also 30% slower than no stages. Built on 2026-11-30 (item 1 above).
- **Warp cycles per instruction differ by stage count** (*read*: ncu, one cold launch each). The loop with 2, 3 or 4
  steps a pass runs at 21 warp cycles an executed instruction; with 8, and the hand-written form that loads 2 tiles of
  one element before the next element, at 11 to 14. All have an L1 hit rate of 74.85% (4 loads a 128-byte line). The
  cause is not known; until it is, a stage count of 3 stays at 8.4 us.
- **A block of a tile launch runs 128 threads where 32 hold the tile** (*read*: PTX and ncu). The other 96 run the
  whole loop and skip only the store (`tid > 31`); achieved occupancy is 8%. With 32 threads a block the times move
  little (8.4 to 8.0 us, 4.5 to 3.9), since the card is mostly idle, but the work is 4 times what is needed.
- **Every element load is guarded by a branch** on its bounds, in the loop too, although the loop's tiles are inside
  the tensor for every step but the last. The whole-run proof of the tiles pass does not reach these loads.

## Against Triton, profiled (2026-11-30) {#triton-profile}

Asked by the owner on 2026-11-30: "Can we use the profiler and compare things with triton again to see if we aren't
missing any feature?" Both kernels profiled with the same tool (`krn/krn.py/roadmap/05-profiling/triton-profile/`):
Nsight Compute's counters through `krn.profile.providers.nv.nsight.counters`, and its source page, which lists the warp
instructions each SASS line executed (`ncu --page source --print-source sass --csv`, with `--import-source yes`; the report
is a `.ncu-repz`). The static SASS of the two kernels says little (krn's holds the fast path and the guarded one of every
copy, 1.3 MB against Triton's 75 KB); the executed counts say what each step pays. The pair is the tutorial product of
float16 tiles, 4096 cubed, a float32 result, both at 128x128 tiles and 128 threads, 4 stages.

| RTX 4090, float16, 4096 cubed | krn, before | krn, now | Triton | cuBLAS (torch) |
|---|---|---|---|---|
| steady time, us | 925 | 913 (899 at 32 of K, 2 stages) | 842 | 822 |
| warp instructions executed | 194.5 M | 143.2 M | 101.3 M | |
| per matrix instruction | 5.8 | 4.3 | 3.0 | |
| registers a thread, blocks a multiprocessor | 255, 2 | 255, 2 | 249, 2 | |
| warps stalled a cycle on the matrix pipe | 5.67 | | 14.95 | |
| L1 and shared-memory throughput | 65% | | 25% | |

Triton is bound by the matrix pipe (15 warps a cycle wait on it); krn waits on a mix (matrix pipe 5.7, `wait` 2.4,
shared-memory pipe 1.0, barrier 0.7) and issues 1.9 times the instructions. By the source page, per matrix instruction
(33.55 M of them in both): `LDSM` 0.38 against 0.25, `LDS` 0.37 against 0.05, `IMAD` and `IADD3` 1.66 against 0.38,
`ISETP` 0.80 against 0.10, `LEA`, `LOP3` and `SEL` 0.62 against 0.10, branches and their reconvergence (`BRA`, `BSSY`,
`BSYNC`) 0.49 against 0, local-memory spills (`STL`, `LDL`) 0.12 against 0, and `LDGSTS` 0.12 against 0.13.

What Triton's code has that krn's lacks, each with what it measured:

1. **One bounds proof for a tile, not one for each run of a copy** (cheap, built). The asynchronous copy of a step
   checked, for each 16-byte run, both ends against both tensors (two 64-bit compares each, a branch and its
   reconvergence): about 110 instructions a step for 4 `cp.async`. `async_store` and `vector_store` now check the tile's first
   and last element once and copy every run with no check of its own where it lies whole, and keep the per-run check for
   a tile at an edge. 194.5 M to 143.2 M instructions (-26%), 925 to 913 us at 16 of K and 973 to 899 at 32 of K and 2
   stages (-8%), nothing at tiles of 64: the kernel is not bound by the issue of instructions at these schedules, so a
   quarter fewer buys a few per cent.
2. **A shared layout that does not conflict** (swizzle; open). `ldmatrix` read 134 M shared wavefronts above its ideal
   33.5 M (5 times the ideal) from krn's rows of 32 bytes (A) and 256 (B), where Triton's read none, and its `cp.async`
   writes 25 M above 17 M (Triton 8.4 M above 17 M). Padding the stage rows until the 8 rows of a block fall in 8
   bank groups (48-byte and 272-byte rows) removed the `ldmatrix` excess and made the kernel slower: 925 to 1,114 us at
   128x128, 16 of K, 4 stages, 1,037 to 1,415 at 64x128 and 2 stages, 1,446 to 2,038 at 64x64 and 4 stages (+20 to
   +41%), because a row that is not a power of two costs a multiply for every address (+16 M `IMAD`) and the padded
   `cp.async` writes conflict in their turn. The form that avoids both is an XOR of the 16-byte chunk index with the row
   (Triton's), which needs a view the tiles pass, the `cp.async` copies and the fragment loads all address through; it is
   the largest open item and was not built. The padding was removed again.
3. **32-bit address arithmetic** (open). The fill path that remains is 45 instructions a step for 4 `cp.async`, almost all
   64-bit adds with carry (`IADD3.X`, `IMAD.X`, `IMAD.WIDE.U32`) of a start that krn counts in `i64` and a stride read
   from the launch. Triton's offsets are `i32` and its divisible strides are constants. A tensor of fewer than 2^31
   elements is a launch fact a specialization could key.
4. **Register pressure** (open). 255 registers and 2.2 M local stores and reloads (`STL`, `LDL`, 1.5% of the instructions)
   against Triton's 249 and none; the accumulators are 128 of them for 128x128 tiles of 4 warps in both, so the rest is
   addresses and predicates (item 3).
5. **A B fragment of four 8x8 blocks in one load** (`ldmatrix.x4.trans`; open, cheap): Triton issues 8.4 M `LDSM`, krn 12.6 M,
   since krn loads B with `x2` for each 8 columns. About 2% of the instructions.
6. **The uniform datapath** (Triton: `UIADD3`, `UISETP`, `USEL`, 8.4 M instructions that run once for the warp). krn
   computes the loop counter and the stage index per lane. Small, and the loop counter is the part that varies least.
7. **A grouped tile order for the L2** (Triton's `GROUP_M = 8`): no gap at this shape, both at 97.6% L2 hit rate.
   It matters when the tiles of a row of C do not fit the L2.

**fp8 on the RTX 4090 (native instruction), krn's 713 us against torch's 474 and Triton's 515 autotuned:** B is read a
byte at a time (item above, [product-schedules.md](product-schedules.md#product-native)), and the shared-memory pipe is
the stall (`mio_throttle` 3.4 warps a cycle); `ldmatrix.trans` has no 8-bit form before sm_120a, and a transposed stage
written by bytes measured 14% slower than the loads it replaced. What would pay is the transposition in registers, 4
bytes of 4 rows at a time through `prmt`, before a 4-byte store: not built.

**The leaderboard's cells where Triton's written kernel beats krn's** are the products at the half types (1.3 to 1.5
times, this page) and fp8, the layer norm, the convolutions and attention
([board-campaigns.md](board-campaigns.md)); the product is the one profiled here, and items 1 to 3 are what it says every
tile loop pays, so they reach those cells too.

### The RTX 5080, float16 and fp8 (2026-11-30) {#triton-profile-5080}
This section is the first reading of the gap; [the one after it](#triton-profile-5080-found) records what the same day found behind it (for fp8, the instruction's own rate). The same two tools on silo (`triton-profile/`: `ncu_compare.py` for the counters, `ncu_source.sh` and `ncu_triton.sh` for
the source page, `dyn_mix.py` for the table below), the same product at 4096 cubed, krn at the best schedule of the sweep
and Triton at its tutorial tile of the same shape. Durations are Nsight Compute's, taken at its locked clocks, 5 to 7%
longer than the steady times of the same kernels (krn_time.py and triton_time.py measure both the same way, the best mean
of 5 batches), and the ratio between the two kernels is the same under either. The counters, the source-page tables and
the upper-bound timings are in `krn/krn.py/evidence/profile/triton-2026-11-30/`; the copies of the code that fake a
feature (`swizzle_read_upper_bound.patch`, `pair_upper_bound.patch`, `vector_hoist_off.patch`) are beside the scripts, and
their results are wrong by construction.

| RTX 5080, float16, 4096 cubed | krn, 128x128, 32 of K, 2 stages | Triton, 128x128x32, 4 stages |
|---|---|---|
| duration under ncu, us (steady, us, TFLOPS) | 1,488.8 (1,393.8, 98.6) | 1,308.2 (1,225.4, 112.2) |
| warp instructions executed | 157.0 M | 75.4 M |
| per matrix instruction (33.55 M of them in both) | 4.68 | 2.25 |
| registers a thread, blocks a multiprocessor | 192, 2 | 216, 2 |
| compute throughput, matrix pipe the largest part | 81.9% | 92.1% |
| L1 and shared-memory throughput | 71.6% | 24.5% |
| warps stalled a cycle on the matrix pipe, `wait`, shared-memory pipe, barrier | 7.66, 3.01, 1.45, 0.29 | 19.9, 4.77, 0.53, 0.84 |
| `LDSM` executed, shared wavefronts ideal, above ideal | 12.58 M, 33.55 M, 167.8 M | 8.39 M, 33.55 M, none |

The issue slots are not the bound: krn's 157 M instructions on 336 schedulers over 1.49 ms leave 13% of them busy. As on
the RTX 4090, Triton's warps wait on the matrix pipe (19.9 a cycle) and krn's spend their stalls on a mix (the matrix
pipe 7.7), with L1 and shared-memory throughput at 72% against 25%. Per matrix instruction krn
issues `IADD` 0.70, `IMAD` 0.69, `LEA` 0.27 and `MOV` 0.21 where Triton issues `IADD` 0.18, `ISETP` 0.10, `SEL` 0.10 and
`IMAD` 0.03: the same 64-bit address arithmetic of items 3 and 4 above. What each missing feature is worth here was
measured by timing a copy of the code with the feature faked (results wrong, the timing is what is read, silo, 4096
cubed, two rounds each, every round within 0.3%):

- **The whole-tile bounds proof of item 1 for the vector store** (`vector_store`, a schedule with no ring, so the tile
  goes through registers): 2,839, 2,524 and 2,806 us become 2,116, 1,703 and 2,281 (-25%, -33%, -19%) at 128x128 and 16
  of K, 64x128 and 32, 64x64 and 32, all with one stage. This is the largest effect of the two hoists on this card, and
  it reaches every tile copy that is not a ring, not only products.
- **A swizzled shared layout (item 2) is worth at most 3% at the best schedule.** `ldmatrix` rows read through an XOR of
  the chunk with the row: B alone 1,394 to 1,351 us (-3.1%) at 128x128, 32 of K, 2 stages; A and B together 1,496 to 1,401
  (-6.4%) at 128x128, 16 of K, 4 stages, and nothing more than B alone at 32 of K. The shared wavefronts above the ideal
  are 5 times it, and removing most of them buys a few per cent, not the 14% to Triton: the kernel's loss is spread over
  the loop's whole instruction stream and not in one pipe.

fp8, the native instruction (`kind::f8f6f4`, `QMMA.16832.F32.E4M3.E4M3`), krn at 128x64 tiles, 32 of K, 2 stages, 128
threads against Triton's `tl.dot` of `float8_e4m3fn` tiles (3 stages, 4 warps):

| RTX 5080, fp8 e4m3, 4096 cubed | krn | Triton 128x64x64 | Triton 128x128x64 |
|---|---|---|---|
| duration under ncu, us (steady, us, TFLOPS) | 892.6 (848.5, 162.0) | 692.4 (648.5, 211.9) | 729.4 (687.3, 200.0) |
| warp instructions executed | 222.0 M | 118.7 M | 100.0 M |
| registers a thread, blocks a multiprocessor | 146, 3 | 166, 3 | 240, 2 |
| compute throughput | 71.6% | 89.5% | 83.6% |
| warps stalled on the matrix pipe, `long_scoreboard`, barrier | 2.75, 1.32, 0.93 | 7.65, none, 1.24 | 6.01, none, 0.77 |

Per matrix instruction (16.78 M of them) krn issues `MOV` 5.24 (40% of its instructions), `IADD` 1.90, `IMAD` 1.84 and
`LDS`, `LDGSTS`, `LDSM` 0.38 each; Triton issues `LDS` 2.10, `PRMT` 1.50 (it reads B as bytes and permutes them in
registers, no `ldmatrix.trans`), `ISETP` 0.43, `IADD` 0.43, `SEL` 0.35 and `LDSM` 0.25.

- **The `MOV`s are register pairs that do not exist.** `ldmatrix.m16n16.x2.trans.b8` returns four registers, the 8
  columns of one block in registers 0 and 2 and the next 8 in 1 and 3, and the matrix instruction takes its two B
  registers as an adjacent pair, so ptxas copies a pair before every instruction (2 `MOV`s a `QMMA`) and parks the
  accumulators in other registers around them (the SASS of the loop is 16 `QMMA` among 85 `MOV`s). With the pair taken
  as registers 0 and 1 (wrong results, timing only) the kernel takes 849 to 821 us at 128x64 tiles (-3.3%) and 889 to
  849 at 128x128 (-4.5%), so the copies cost that and not the 40% their share of the instructions suggests. What would remove them is a B stage
  whose 16-byte rows hold the low and high halves of K of 8 columns side by side (an 8-byte `cp.async` run each, so no
  copy costs more), which no affine view of a (k, n) tile gives: a split view of the stage, with the swizzle of item 43.
- **The rest of the 24 to 31% is not located.** The matrix pipe is idle more often in krn (waited on 2.75 warps a cycle
  against 6 to 8, compute throughput 72% against 84 to 90%), and krn has stalls Triton lacks: `long_scoreboard` 1.32 and
  barrier 0.93. A deeper ring is not the answer by itself: the sweep measured 3 and 4 stages at 32 and 64 of K slower than
  2 ([product-schedules.md](product-schedules.md#product-native)). Candidates not yet measured: a step of 16 `QMMA` a
  warp between two barriers (Triton's step is 32 at 64 of K), and the 64-bit address arithmetic that is 3.7 of krn's
  instructions a `QMMA` against Triton's 0.55.

Against cuBLASLt (torch's `_scaled_mm` and krn's `lib.matmul`) at fp8, 4096 cubed: the kernel is
`nvjet_sm120_qqsss_mma_128x160x128_2_64x40x128_tmaAB` in torch and `..._160x128x128_2_80x32x128_tmaAB` in krn's library,
the same code at 362 us under ncu, 37.7 M and 38.3 M instructions (a sixth of krn's written kernel's 222 M), 255
registers, 256 threads, compute throughput 87 to 89%, tiles of 128 deep in K loaded by tensor-map copies (TMA, which the
kernel's name shows an sm_120 card runs; krn has no form of it, and [the list](#the-list) item 11 pairs it with
`wgmma`). The leaderboard's row of each includes the transposition of B that
`_scaled_mm` and cuBLASLt's TN layout ask for: torch's `transpose_copy_tiled_kernel` takes 21 us, krn's `copy_matrix` 172
(item 50), which is the whole difference between torch's 386 and the library's 534. On the RTX 4090 both run
`sm89_xmma_gemm_e4m3f32_..._tilesize128x64x64_stage4_warpsize2x2x1_tensor16x8x32` (434 us under ncu, 97.2 M instructions,
224 registers, 128 threads, matrix pipe the largest stall at 7.6 warps a cycle) against krn's 752 us and 167 M at 128x128,
32 of K, 3 stages and 255 registers: the same `m16n8k32` instruction in 1.7 times the time, and the library row's 577 is
436 for the kernel and 121 for `copy_matrix`.

### What the same day's measurements found behind the gap (2026-11-30, later) {#triton-profile-5080-found}
The RTX 5080 fp8 gap above was mostly the instruction's own rate. A loop of nothing but the instruction (raw PTX, 4 warps
a block, 3 blocks a multiprocessor, 16 independent accumulators in place, no loads: `product-schedules/probes/qmma_rate.py`)
runs at, in TFLOPS:

| Instruction (RTX 5080) | 16 or 32 or 64 of k | TFLOPS |
|---|---|---|
| `mma.sync m16n8k16`, float16 into float32 | 16 | 122 |
| `m16n8k32 kind::f8f6f4`, any of the 25 pairings | 32 | 244 |
| `kind::mxf8f6f4.block_scale.scale_vec::1X ue8m0`, any pairing with an e4m3 or e5m2 operand | 32 | 485 |
| the same, both operands e3m2, e2m3 or e2m1 | 32 | 244 |
| `m16n8k64 kind::mxf4 ... scale_vec::2X ue8m0`, e2m1 | 64 | 970 |
| `m16n8k64 kind::mxf4nvf4 ... scale_vec::4X ue4m3`, e2m1 | 64 | 971 |

cuBLASLt's fp8 kernel reaches 380 and its float16 kernel 114 (93% of 122); Triton's fp8 212, which is 87% of the 244 it
can reach (it has only the plain form), and its float16 112. krn's plain `kind::f8f6f4` loop was at 169 (69% of 244) and
its float16 loop at 98.6 (81% of 122). **A product of unscaled codes with an e4m3 or e5m2 operand now takes the
block-scaled instruction with both scales 1** (ue8m0 127; `Target.matrix_instruction`): the same exact products at twice the
instruction rate, 849 to 749 us at 128x64 tiles and 889 to 674 at 128x128 (-24%), and the best of five schedules 788 to 674
us (205 TFLOPS), level with Triton's 648 to 678 on its own tiles. krn's loop is now at 42% of the 485 the instruction can do,
where cuBLASLt's is at 78%. Pairs of 6 and 4-bit codes run at 244 in either form and keep the plain one (787 and 760 us,
unchanged).

What each suspect measured (silo, 4096 cubed, two rounds each, steady us; "faked" is a copy of the code that does the
thing wrongly where the result is not read, patches in `triton-profile/`):

| Suspect | Measured | Verdict |
|---|---|---|
| The `MOV` pair before every fp8 `QMMA` (ldmatrix returns a B fragment's two registers apart) | faked adjacent: plain rate -3.3% and -4.5%; scaled rate 673 to 697 and 750 to 750 | no gain at the rate that matters, not built (item 49) |
| The accumulator tied to the result in the inline asm; the order of the 4 by 4 `QMMA`s | same SASS, same time (673 and 673) | nothing to build |
| 3 stages, or a K step of 64, in the ring | 671 to 677 and 690 | the copy's `long_scoreboard` wait goes away at 3 stages and the time does not move: the loop waits on its instruction chains (`wait` 26%, `short_scoreboard` 14% of the stall samples) |
| 64-bit index arithmetic in the tile copies | faked `i32`: fp8 674 to 658 (-2.3%) at 128x128 and 750 to 692 (-7.8%) at 128x64, float16 1,394 to 1,387 (-0.5%) | worth building for the small fp8 tiles; the size class has to key the compiled kernel (item 44) |
| A swizzled shared layout | at most 3% (float16, B read through an XOR), 6% at 16 of K | open (item 43) |
| A ring for the block-scaled product | 975 us with no ring at 128x128 and 128 of K, 1,152 with 2 stages (the stages double the block's shared memory, so a multiprocessor holds one block, not two); a 64 of K step cannot take it (2 scale bytes a row is under a `cp.async`) | not built (`scaled_ring.patch` keeps it) |
| The block barrier of each step (it orders the next stage's copies before the reads and this step's reads before the copies that overwrite its slot) | faked away: fp8 672 to 591 us (-12%), float16 1,391 to 1,375 (-1.1%); the copy's `wait_group` alone: fp8 672 to 651 (-3%), float16 -0.1% | the largest single cost found at the doubled rate. Built and measured 2026-11-30 (item 55): two mbarriers a slot, every thread's copies arriving with `cp.async.mbarrier.arrive.noinc` (inline PTX, libNVVM takes no intrinsic for it) and a step waiting on its own slot alone (`mbarrier.try_wait`, so sm_90 and newer). On the RTX 5080 over 96 schedules it is 2 to 10% slower with 128 threads and level with 256 (geometric means 0.97 to 1.07); the best schedule of each cell moves from 675 to 657 us for fp8 at 4096 cubed and from 1,396 to 1,427 for float16. The wait for every thread's copies costs what the block barrier did; the cost the fake removed is the warps waiting for each other, which a producer warp issuing tensor-map copies removes (hopper.md items 2 to 4). Taken out again; `triton-profile/stage_mbarriers.patch` keeps it |
| Tensor-map copies | not measured; cuBLASLt's kernel runs 38 M instructions against krn's 154 M | open (item 51) |

The block-scaled MXFP8 product itself is 975 us (141 TFLOPS) at 128x128 tiles, 128 of K and 128 threads (256 threads take
1,458 and a K step of 64 takes 1,410; the 1,807 of the earlier note was another schedule). Two codes to a byte doubles the rate again (970 against 485), which a tile of
packed bytes would reach for NVFP4 and packed MXFP4: not built.

## The list

| # | Feature | From | krn today | Cells it reaches | Effort |
|---|---|---|---|---|---|
| 1 | Asynchronous copies in the staged loop (`cp.async`, `wait_group`), tiles of step k+1 issued while step k multiplies | CUDA, Triton `num_stages` | built 2026-11-30 for a loop of one product; the convolution's tap loop and converted operands are not on it | square products, attention, forward convolutions | M |
| 2 | Barrier dropped where a thread reads only what it stored | CUDA memory model | built today for loops with no product | M1 | S |
| 3 | Strided and im2col tile read | Triton block pointers, TMA im2col (*unread*) | The public convolution gathers strided inputs on all three spatial ranks. Tiled strided and im2col reads remain open. | 8 forward convolutions, strided 1-D convolutions | M |
| 4 | Implicit-GEMM convolution, taps as the K loop | Triton's version in `tests/bench/L1_convolution/_triton.py`, CUTLASS | krn's kernel is level with cuDNN, 1.5 to 2.1 times behind Triton | 8 forward convolutions on the RTX 5080 | M |
| 5 | Several reductions of one row in one pass | Triton layer norm tutorial, Liger-Kernel | absent; a row tile is staged again for the second reduction | cross entropy at half types, normalization, softmax | M |
| 6 | Combiners: Welford's mean and variance, online softmax | FlashAttention, Welford | absent | normalization, softmax, attention | S |
| 7 | Persistent kernels: one block a multiprocessor looping over tiles | Triton persistent matmul tutorial | absent | small products, M1, scans of many short rows | M |
| 8 | Tile order grouped for L2 reuse | Triton matmul tutorial | absent as a launch order | large products and convolutions | S |
| 9 | Split-K and Stream-K | CUTLASS | absent; cuBLASLt does it inside the library | the tall product, small M with large K | M |
| 10 | `stmatrix` and an epilogue through shared memory | PTX ISA | absent | accumulator stores of products and convolutions | S |
| 11 | `wgmma` fed by tensor-map copies | PTX ISA | absent; not on our cards (sm_120, sm_89) | none today | L, deferred |
| 12 | Block-scaled matrix instruction for fp8 and fp4 on sm_120 | PTX ISA | built 2026-11-30 for codes one to a byte (`Tile.scaled`, `kind::mxf8f6f4`, exact on the RTX 5080); the packed forms (`kind::mxf4`, `kind::mxf4nvf4`: NVFP4) are measured on raw PTX (970 TFLOPS, twice the byte form) and wait for a tile of packed bytes; a ring for a scaled product was built and is slower than the plain loop (1,152 against 975 us) ([product-schedules.md](product-schedules.md#product-scaled)) | fp8 and fp4 products | M left |
| 13 | Warp roles with `setmaxnreg` | PTX ISA, FlashAttention-3 | producer and consumer order only; sm_90 and later | attention | L, deferred |
| 14 | Launch bounds: minimum blocks a multiprocessor and a register cap | CUDA `__launch_bounds__` | *read*: only `maxntid` is emitted | register-heavy kernels: attention, convolution, fp4 layer norm | S |
| 15 | Programmatic dependent launch | CUDA 12 launch attributes, `griddepcontrol` | absent | chains of small kernels: phased plans, scans | S |
| 16 | Graph replay with new arguments and no rebuild | `cuGraphExecKernelNodeSetParams` | partial (`runtime/recorded_graph.py`) | scans (31 us of host time), small calls | S |
| 17 | Results from a stream-ordered pool | `cuMemAllocAsync` | partial (`runtime/shared_pool.py`); the driver's pool is *unread* | calls that allocate their result | S |
| 18 | L2 persistence for a hot region | CUDA access policy window | absent | attention keys and values, repeated weights | S |
| 19 | Cache hints on loads and stores | PTX `createpolicy`, `evict_last` | partial (`ldca`, `stcg`, `prefetch_l1`) | maps, scans, streaming reductions | S |
| 20 | Read-only, non-aliasing arguments known to the backend | CUDA `const __restrict__` | *read*: element loads are `ld.global.nc`; vector loads unchecked | every bandwidth cell | S |
| 21 | `redux.sync` for integer warp reductions | CUDA cooperative groups | partial; whether sm_89 takes it is *unread* | reductions, histograms | S |
| 22 | Cluster multicast copies and reductions | CUDA clusters | cluster launch and DSMEM present, multicast absent; not sm_89 | the cluster problem | M, deferred |
| 23 | Device algorithms beyond a scan: sort, select, unique, by-key reductions | CCCL (`cuda.cccl`) | *read*: `krn.lang.nv.cccl` has the sum scan only | histograms, any sort or unique problem | M |
| 24 | cuBLASLt grouped products and its heuristic's top choices timed | cuBLASLt | partial (`krn.lang.nv.cublaslt`) | batched products | S |
| 25 | cuDNN's graph API: fused convolution, bias and activation; attention | cuDNN frontend | `krn.lang.nv.cudnn` calls the legacy convolution | forward convolutions, attention | M |
| 26 | cuFFT, cuTENSOR and cuSOLVER bodies | NVIDIA libraries through nvmath-python | absent | no folder yet | M |
| 27 | Stream priorities | `cuStreamCreateWithPriority` | absent | the stream replay problem | S |
| 28 | Compiled kernels kept across processes | CUDA module cache, `MTLBinaryArchive` (*unread*) | `cache/` keeps device code; Metal pipelines are rebuilt | the 3.4 s import, first calls, session time | M |
| 29 | Metal function constants | Metal Shading Language spec | absent | normalization, scans, pooling on the M4 Pro | M |
| 30 | MLX's steel products and convolutions: tile shapes, wide fragments, block order | `mlx/backend/metal/kernels/steel` | simdgroup matrix calls in `krn.lang.apple` | products 1.6 to 2.3 times behind, 18 convolutions, the bfloat16 product | L |
| 31 | MLX's reduce and scan layout: a kernel a memory layout, several items a thread | `mlx/backend/metal/kernels` (`reduce.h`; `scan.h` was *unread*) | partial | reductions over an axis, scans 1.5 times behind, long normalization rows | M |
| 32 | Several values a thread with vector types, a scalar tail | MLX `unary.h`, `binary.h`, `copy.h` | absent on the IL path, read 2026-12-05 ([anatomy](anatomy.md#anatomy-causes)): an NVIDIA `items` loop is a grid-stride loop of one 4-byte access a step, its items a grid apart, and Metal's is one element a thread | every map on both vendors, E_functions first | M |
| 33 | Metal 4 tensors and `matmul2d` | WWDC 2025 and 2026 sessions (*unread*) | absent; needs an M5 | none today | L, deferred |
| 34 | MLX's kernels for the M5's accelerators | MLX repository listing | absent; needs an M5 | none today | L, deferred |
| 35 | Fusion of several host operations into one kernel | MLX `mx.compile`, `async_eval` | inlining inside one kernel only | cells made of several small operations | L |
| 36 | Many dispatches a command buffer, committed by count or bytes | MLX `device.cpp` (*unread*) | an open command with a keeper; committed by 256 launches or 256 MiB | the Mac's small launches, 11 normalization cells | M |
| 37 | MPSGraph executables compiled once a shape | Apple `MPSGraphExecutable` | graphs are cached a problem and encoded each call, 100 us a call | 3-D convolutions and the smallest cells | M |
| 38 | A size-class pool of result buffers on Metal | MLX allocator (*unread*) | partial (`runtime/shared_pool.py`); no `MTLHeap` | host time of calls that allocate | S |
| 39 | Residency sets and argument buffers | Apple Metal | absent | per-dispatch cost of small kernels | M |
| 40 | Shared events and parallel encoders | Apple Metal (*unread*) | absent | multi-stream cases on the Mac | S |
| 41 | Stall reasons and achieved occupancy in krn's own reports | Nsight Compute, CUPTI | CUPTI bindings in `profile/providers/nv`; ncu was used by hand today | every cell: naming what bounds a kernel | M |
| 42 | SASS beside a competitor's for one shape | `nvdisasm`, Nsight Compute's source page | built 2026-12-05 as a bench plugin ([anatomy](anatomy.md#anatomy-tool)): every kernel a session launches, any language, its cubin through CUPTI, static instructions by class, no profiler privilege; executed counts still from `ncu --page source` (`triton-profile/`) | every cell | S left: `--bench-anatomy` after board 9 |
| 43 | An XOR-swizzled shared layout: a view the tile store, the `cp.async` copy and the `ldmatrix` rows all address, so a row is not padded | Triton, CUTLASS | absent; `ldmatrix` reads 5 times its ideal shared wavefronts from a row of 32 or 256 bytes, and padding the row measured 20 to 41% slower ([above](#triton-profile)); an XOR read upper bound is worth 3% at the RTX 5080's best float16 schedule and 6% at 16 of K ([RTX 5080](#triton-profile-5080)) | every staged product and convolution | M |
| 44 | 32-bit index arithmetic where a launch's tensors have fewer than 2^31 elements, and constant divisible strides | Triton | absent; indices count in `i64`, strides are launch values: about 70 instructions a step for 4 `cp.async` of a product. Measured with the tile copies computing in `i32` (2026-11-30, results right below 2^31): fp8 on the RTX 5080 674 to 658 us (-2.3%) at 128x128 and 750 to 692 (-7.8%) at 128x64, float16 1,394 to 1,387 (-0.5%); the size class is not yet a key of the compiled kernel | every tile loop | M |
| 45 | One `ldmatrix.x4.trans` for two 8-column blocks of B | Triton | absent; one `x2` a block (12.6 M `LDSM` against 8.4 M) | float16 and bfloat16 products, 2% of their instructions | S |
| 46 | B staged transposed in registers (4 rows of bytes through `prmt`, a 4-byte store) | CUTLASS | absent; fp8 on sm_89 reads B a byte at a time, and a transposed stage written by bytes measured 14% slower | fp8 products on sm_89, sm_90a and sm_100a | M |
| 47 | A ring for a block-scaled product | cuBLASLt, CUTLASS | absent; each step stages its codes and scales between two barriers (1,807 us against 811 unscaled at 4096 cubed) | MXFP8 products | M |
| 48 | A tile of packed bytes read as pairs, and `kind::mxf4` and `kind::mxf4nvf4` | PTX ISA | the instructions and their layouts are measured on raw PTX ([product-schedules.md](product-schedules.md#product-scaled)); no tile | NVFP4 and packed MXFP4 products | M |
| 49 | A B stage of bytes whose 16-byte rows pair the low and high halves of K of 8 columns, so `ldmatrix.m16n16.trans.b8` returns the two registers of a B fragment adjacent | Triton reads bytes and permutes them (`PRMT`) | absent; ptxas copies a pair before every `QMMA` (5.24 `MOV` a matrix instruction at the plain rate). Measured with the pair faked: 3 to 5% at `kind::f8f6f4`, and none at the doubled rate (697 against 673 us at 128x128; 750 against 750 at 128x64), so it was not built | fp8, fp6 and fp4 products on sm_120a | M, measured no gain |
| 50 | A transposing copy through shared memory: loads along the source's contiguous axis, stores along the result's | torch's `transpose_copy_tiled_kernel`, CUTLASS | built 2026-11-30 (`Context.units`, the tiles pass `Plan.transposed`): 4,096 square bytes 113 (cold 172) to 29 us, float16 133 to 41, float32 216 to 166 (the memory's rate); torch's takes 21 | the fp8 library row of the RTX 5080 (534 to 453 us), every `.T.copy()` | S, built |
| 51 | Tensor-map (TMA) copies feeding `mma.sync` on sm_120 | cuBLASLt's `nvjet_sm120_..._tmaAB` kernels | absent (item 11 pairs the copy with `wgmma`); the RTX 5080 runs them in cuBLASLt's own fp8 kernel, 362 us for 4096 cubed with 38 M instructions against krn's 222 M and Triton's 100 to 119 M | fp8 and float16 products on the RTX 5080 | L |
| 52 | The block-scaled matrix instruction for a product of unscaled codes (both scales 1), twice the rate of `kind::f8f6f4` | found by a raw rate probe, `qmma_rate.py` (485 against 244 TFLOPS on the RTX 5080); cuBLASLt's fp8 kernels | built 2026-11-30 (`Target.matrix_instruction`): fp8 pairs with a byte of e4m3 or e5m2, 889 to 674 us at 128x128; pairs of 6 and 4-bit codes run at 244 in either and keep the plain form | fp8 products on sm_120a and sm_121a | S, built |
| 53 | Stores of the accumulator fragments that convert to float16 or bfloat16 (an epilogue with no tile in shared memory) | CUTLASS epilogues, Triton's `tl.store` of a converted tile | built 2026-11-30 (`nv.mma_store_c`, `_direct_consumer` through the cast): the half-type board cells 1,761 to 1,429 us (RTX 5080) and 1,198 to 948 (RTX 4090) | half-type products | S, built |
| 54 | A mixed pair of narrow floats on the float16 matrix route | CUTLASS converters | built 2026-11-30 (`capture.accumulate`): e5m2 by e2m1 on the RTX 4090 took the register route | mixed narrow products on cards without the pair | S, built |
| 55 | Stage barriers of their own: each slot a full and an empty `mbarrier` (`cp.async.mbarrier.arrive`, `try_wait`) in place of one block barrier a step | CUTLASS pipelines, cuBLASLt's kernels | absent; the step's barrier faked away gains 12% of fp8 and 1% of float16 ([above](#triton-profile-5080-found)); `krn.lang.nv` has mbarriers for bulk copies | fp8 products on sm_120a, the staged loops generally | M |
| 56 | Pointer alignment and offset divisibility in the key, the offset folded into the pointer, and an IL analysis of contiguity, divisibility and constancy that widens accesses | Triton's specialization (divisible by 16, equal to 1) and `AxisInfo` | absent: every pointer parameter is `.align 1` and the view's offset a launch value added to each index ([anatomy](anatomy.md#anatomy-causes)) | every bandwidth cell | M |
| 57 | A tile's distribution as an IL type (elements a thread, lanes, warps, order) with explicit conversions, so tiles whose readers share it stay in registers | Triton's blocked layout and `convert_layout` | only cyclic, as a decision string; a tile read by two loops is kept in shared memory (softmax: 16 stores, a barrier and 16 loads a thread for a row its threads already hold) | softmax, norms, losses, scans | L |
| 58 | A `keepdims` reduction's broadcast as a uniform value, never storage | Triton, CUB | absent: softmax stores its row max 1,024 times in shared memory and reads it 32 times a thread | every row reduction followed by a map | S |
| 59 | Ranks and grid sizes read from the plan: `ctaid.x` for a one-axis grid | Triton, CUDA C++ as written | absent: `nvvm/coordinates.py` lowers every rank over three axes although the plan fixes the other two at 1 | every kernel, a few instructions | S |
| 60 | A NaN-keeping float max as one `max.NaN.f32` | PTX ISA (sm_80 and later) | three instructions: compare, unordered compare, select | max reductions, softmax, pooling | S |
| 61 | A scan whose lanes carry their values in registers between passes, the mask recomputed at the store, and a conflict-free transpose | CUB `BlockScan`, `BlockLoad` with a warp transpose | the row and a byte mask both kept in shared memory; each lane reads `lane * 8 + k`, an 8-way bank conflict, twice | the scans | M |

## Order

1. Finish item 2's open findings: the idle threads of a tile block, the guarded loads, and the cause of the cycles per
   instruction at 2 to 4 stages (ncu's source view on the kept SASS). They reach every tile loop, not only M1.
2. Item 41, in the smallest form: one function that runs ncu on a kernel and returns duration, cycles per
   instruction, hit rates and occupancy, so that the next cause is read and not guessed.
3. Items 5 and 6: one pass for several reductions, which reach both vendors and the most cells.
4. Items 3 and 4: the strided read and the tap-major convolution, the largest gap left on the RTX 5080.
5. Item 32, then 36 with 38, for the M4 Pro's maps and small launches.
6. Items 14, 15 and 16, each small and each checked on a cell before it is kept.

## Not to copy

- A kernel body given as a string of Metal Shading Language or C++ (`mx.fast.metal_kernel`, CUTLASS templates): krn
  writes no C. Vendor code is read as a design and expressed in krn's IR.
- A change of precision the types do not show: fast-math by default, TF32 for a float32 product, half accumulators.
- Fusion that reorders float additions: the stated reduction order is kept.
- Vendor names outside `krn.lang.<vendor>`.
- Techniques only for hardware we do not own (items 11, 13, 22, 33, 34), until such a card is on the board.

## What the study could not read

The CUDA Programming Guide's sections (the fetch returned a contents page), the two WWDC sessions, MLX's `scan.h`, its
allocator and its device code, and Triton's tutorials. Items that rest on those say *unread* above.
