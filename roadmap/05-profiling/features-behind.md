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

## The list

| # | Feature | From | krn today | Cells it reaches | Effort |
|---|---|---|---|---|---|
| 1 | Asynchronous copies in the staged loop (`cp.async`, `wait_group`), tiles of step k+1 issued while step k multiplies | CUDA, Triton `num_stages` | built 2026-11-30 for a loop of one product; the convolution's tap loop and converted operands are not on it | square products, attention, forward convolutions | M |
| 2 | Barrier dropped where a thread reads only what it stored | CUDA memory model | built today for loops with no product | M1 | S |
| 3 | Strided and im2col tile read | Triton block pointers, TMA im2col (*unread*) | absent; a strided convolution is refused | 8 forward convolutions, strided 1-D convolutions | M |
| 4 | Implicit-GEMM convolution, taps as the K loop | Triton's version in `tests/bench/L1_convolution/_triton.py`, CUTLASS | krn's kernel is level with cuDNN, 1.5 to 2.1 times behind Triton | 8 forward convolutions on the RTX 5080 | M |
| 5 | Several reductions of one row in one pass | Triton layer norm tutorial, Liger-Kernel | absent; a row tile is staged again for the second reduction | cross entropy at half types, normalization, softmax | M |
| 6 | Combiners: Welford's mean and variance, online softmax | FlashAttention, Welford | absent | normalization, softmax, attention | S |
| 7 | Persistent kernels: one block a multiprocessor looping over tiles | Triton persistent matmul tutorial | absent | small products, M1, scans of many short rows | M |
| 8 | Tile order grouped for L2 reuse | Triton matmul tutorial | absent as a launch order | large products and convolutions | S |
| 9 | Split-K and Stream-K | CUTLASS | absent; cuBLASLt does it inside the library | the tall product, small M with large K | M |
| 10 | `stmatrix` and an epilogue through shared memory | PTX ISA | absent | accumulator stores of products and convolutions | S |
| 11 | `wgmma` fed by tensor-map copies | PTX ISA | absent; not on our cards (sm_120, sm_89) | none today | L, deferred |
| 12 | Block-scaled matrix instruction for fp8 and fp4 on sm_120 | PTX ISA | partial (`frontend/block_scaling.py`); whether products take it is *unread* | fp8 and fp4 products | M |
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
| 32 | Several values a thread with vector types, a scalar tail | MLX `unary.h`, `binary.h`, `copy.h` | NVIDIA maps a run to a vector; Metal's `items` loop is one element a thread | half-float maps on the M4 Pro | M |
| 33 | Metal 4 tensors and `matmul2d` | WWDC 2025 and 2026 sessions (*unread*) | absent; needs an M5 | none today | L, deferred |
| 34 | MLX's kernels for the M5's accelerators | MLX repository listing | absent; needs an M5 | none today | L, deferred |
| 35 | Fusion of several host operations into one kernel | MLX `mx.compile`, `async_eval` | inlining inside one kernel only | cells made of several small operations | L |
| 36 | Many dispatches a command buffer, committed by count or bytes | MLX `device.cpp` (*unread*) | an open command with a keeper; committed by 256 launches or 256 MiB | the Mac's small launches, 11 normalization cells | M |
| 37 | MPSGraph executables compiled once a shape | Apple `MPSGraphExecutable` | graphs are cached a problem and encoded each call, 100 us a call | 3-D convolutions and the smallest cells | M |
| 38 | A size-class pool of result buffers on Metal | MLX allocator (*unread*) | partial (`runtime/shared_pool.py`); no `MTLHeap` | host time of calls that allocate | S |
| 39 | Residency sets and argument buffers | Apple Metal | absent | per-dispatch cost of small kernels | M |
| 40 | Shared events and parallel encoders | Apple Metal (*unread*) | absent | multi-stream cases on the Mac | S |
| 41 | Stall reasons and achieved occupancy in krn's own reports | Nsight Compute, CUPTI | CUPTI bindings in `profile/providers/nv`; ncu was used by hand today | every cell: naming what bounds a kernel | M |
| 42 | SASS beside a competitor's for one shape | `nvdisasm` | absent as a tool | convolution and cross entropy cells | S |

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
