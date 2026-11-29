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
| - | One body a class of device for a host function | `krn.lib.general.General`: `.on(condition)` bodies call `krn.lang.<vendor>.<library>`, the first call of a problem times the bodies that take it | An Apple GPU now measures MPSGraph against krn's own kernel for a convolution, a reduction and a scan; the cells are not re-timed yet |

## Found while building, open

- **The staged ring was never asynchronous** (*read*: kept PTX). Before today a three-stage ring was a load, a store to
  shared memory, a `bar.sync` and a load back, each step; the PTX held no `cp.async`. Item 1 below is therefore still
  to build for loops that feed a product.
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
| 1 | Asynchronous copies in the staged loop (`cp.async`, `wait_group`), tiles of step k+1 issued while step k multiplies | CUDA, Triton `num_stages` | *read*: primitives in `krn.lang.nv`; the ring is synchronous | square products, attention, forward convolutions | M |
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
