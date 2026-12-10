# [ ] Hopper (sm_90a) in krn: warpgroup products, tensor copies and specialized warps {#hopper}

The owner, 2026-11-30: "start integrating hopper sm90 tools into krn." The first rows on a GH200
([product-schedules.md](../05-profiling/product-schedules.md#product-gh200)) put krn's float16 product at 4096 cubed at
1,793 us against cuBLAS's 341 (about 400 TFLOP/s): krn runs Ampere's `mma.sync` fed by `cp.async` there, and cuBLAS
runs Hopper's warpgroup instruction fed by tensor-map copies. By the board's rule for products
([board-campaigns.md](../05-profiling/board-campaigns.md#board-product-oracle)) cuBLAS through `nvmath` is the row to
match.

What krn has today on sm_90a: clusters and distributed shared memory (`C4_cluster_dsmem`), mbarrier phases
(`M2_mbarrier_phases`), the one-dimensional bulk copy (`cp.async.bulk`, `M3_bulk_copy_tma`), `fence.proxy.async`, and
the `BULK_COPY` feature that the `WarpSpecialized` schedule names. What it lacks: any `wgmma` printer (the target facts
say so: "Hopper's wgmma has no printer, so sm_90a names mma.sync's block"), tensor maps and `cp.async.bulk.tensor`,
`setmaxnreg`, `stmatrix`, `elect.sync`, and a warp-specialized schedule (refused by name today).

### Ragged bulk copies

The bulk-copy example transfers complete 1,024-byte blocks and writes only the requested elements.
Its staging kernel can now iterate over the padded output while reading a shorter input under
`i < x.shape[0]`. All seven decade sizes produce a valid staging launch on SM90a. The assembled
entry contains the asynchronous bulk copy and the transaction-barrier wait. A run of these sizes
on whole Hopper and a named MIG slice is still needed. [Case and current receipts](../../evidence/bench/leaderboard/examples/M3_bulk_copy_tma/M3_bulk_copy_tma.md) · [Compiler and device checks](../../evidence/bench/leaderboard/bulk-copy-guards/)

The competing descriptor implementations have different transfer sizes. Triton requests one
256-word tile, while Helion requests a 4 × 256-word box. Helion previously generated pointer
loads and stores for the smallest sizes. With a full physical box it generates descriptor
accesses. Keep the logical size and physical transfer visible when interpreting the small rows.
KRN stages MXFP8 by decoding its scales in software on Hopper before the same int32 bulk copy.
Per-axis launch validation also checks scalar and atomic operands before explicit or inferred
launches. Whole-Hopper qualification includes both guarded matrix tails and the decoder’s
short, single-part path, which leaves its statistics workspace unused.
[Target code and padded operands](../../evidence/bench/leaderboard/bulk-copy-guards/checks.log)

## Items, in order {#hopper-items}

1. [ ] **The warpgroup product** {#hopper-wgmma}. `wgmma.mma_async.sync.aligned.m64nNk16` for float16 and bfloat16 into
   float32, `k32` for e4m3 and e5m2, `k8` for tf32, with `wgmma.fence`, `commit_group` and `wait_group`. Operands in
   shared memory are read through 64-bit matrix descriptors (start address, leading and stride byte offsets, swizzle
   mode), so the stage layout must be one of the swizzles the descriptor names (128-, 64- or 32-byte). The matrix pass
   takes it as a route on sm_90a beside `mma.sync`, the target facts declare its shapes, `explain()` names it. Check:
   exact integer-valued products at every shape of `test_tensor_core_shapes`, then the board's square product.
2. [ ] **Tensor-map copies** {#hopper-tma}. A tensor map made on the host at launch (`cuTensorMapEncodeTiled` through
   `cuda.bindings.driver`), passed as a grid-constant parameter, and `cp.async.bulk.tensor.2d.shared::cluster.global`
   completing on an mbarrier with `expect_tx`. It feeds the ring's slots in place of `cp.async`, one thread issuing a
   whole tile. sm_120 has the same copy (features-behind item 51: cuBLASLt's fp8 kernel on the RTX 5080 uses it), so
   this item serves both.
3. [ ] **Stage barriers of their own** {#hopper-mbarrier-ring}. Each slot of the ring gets a full and an empty mbarrier
   (arrive, `try_wait.parity`), replacing the block barrier of each step. On the RTX 5080 faking that barrier away took
   fp8 from 672 to 591 us (features-behind item 55), so it lands on sm_120 first and becomes the ring of the
   warpgroup product here.
4. [ ] **Warp specialization** {#hopper-warp-specialized}. Producer warps issue the tensor copies, consumer warpgroups
   multiply, `setmaxnreg` gives the consumers the registers the producers give up; `schedule=WarpSpecialized()` stops
   being refused on targets with `BULK_COPY`. Ping-pong of two consumer warpgroups after it.
5. [ ] **Clusters for the product** {#hopper-cluster-multicast}. A cluster of blocks shares an operand tile through
   multicast tensor copies; krn's clusters and distributed shared memory exist, the multicast does not.
6. [ ] **The epilogue** {#hopper-epilogue}. `stmatrix` and a tensor-map store for the output tile, with the converting
   store of float16 and bfloat16 outputs.

## The forms, read from PTX ISA 9.5 (2026-11-30) {#hopper-forms}

**The warpgroup product.** `wgmma.mma_async.sync.aligned.m64nNk16.f32.f16.f16 d, a-desc, b-desc, scale-d, imm-scale-a,
imm-scale-b, imm-trans-a, imm-trans-b;` (bf16 the same; `k32` for e4m3 and e5m2, `k8` for tf32), N any multiple of 8
from 8 to 256, A from shared memory through a descriptor or from registers (`d, a, b-desc, ...`). `scale-d` false
writes `D = A*B` (the first step), true accumulates. The four warps of a warpgroup issue it together; warp `w` holds rows
`16w` to `16w + 15` of the 64, and within a warp the accumulators follow the m16n8 fragment of `mma.sync` once for each 8
columns: N/2 float32 registers a thread (to be confirmed on the device before the printer relies on it).
Ordering: `wgmma.fence` before the first `mma_async` that reads registers written by ordinary code, `commit_group` after
a step's instructions, `wait_group N` before reading the accumulators or reusing a stage, and `fence.proxy.async` between
ordinary stores to shared memory and an `mma_async` that reads them (a stage written by `cp.async` or by threads; a stage
written by a tensor-map copy needs none).

**The matrix descriptor**, 64 bits: start address bits 0 to 13, the leading byte offset bits 16 to 29 and the stride
byte offset bits 32 to 45, each encoded as `(x & 0x3FFFF) >> 4`; the base offset bits 49 to 51 (swizzled modes only); the
swizzle bits 62 to 63 (0 none, 1 128-byte, 2 64-byte, 3 32-byte). Operands are laid out in core matrices of 8 rows by 16
bytes; the swizzle atom is 8 by 8 core matrices at 128 bytes, 8 by 4 (K-major) or 4 by 8 (MN-major) at 64, 8 by 2 or 2 by 8
at 32, 8 by 1 or 1 by 8 with none. So the ring's stage layout becomes a swizzled tile the descriptor names, not the
padded rows of today.

**The tensor-map copy.** The host makes a 128-byte `CUtensorMap` with `cuTensorMapEncodeTiled` (`cuda.bindings.driver`):
data type, rank, global address, dims, byte strides (multiples of 16), the box (the tile), element strides, interleave,
swizzle (matching the descriptor's), L2 promotion and the out-of-bounds fill (zeros, which gives the ragged edges for
free). The kernel takes it as a `.param .align 64 .b8 [128]` grid-constant parameter, and one thread issues
`cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [stage], [map, {x, y}], [bar];` after
`mbarrier.arrive.expect_tx.shared::cta.b64 _, [bar], bytes;`; consumers wait with `mbarrier.try_wait.parity`.
`fence.proxy.tensormap` orders a map rewritten on the device. sm_120 has the same copy, so the map, the parameter and
the barrier serve both targets.

## How it is tested {#hopper-testing}
krn has no Hopper card of its own; the GH200s are on Miyabi-G. Correctness runs on a MIG slice (`debug-mig`, a quarter
GPU, starts at once on a crowded day), timing on a whole node (`debug-g` for 30 minutes or the interactive line on
`interact-g` for 2 hours), never `short-g` or `regular-g` for a quick check: on 2026-11-30 `short-g` estimated an 11-hour
wait and `debug-g` 3 hours while `debug-mig` started a job at once. The AI agent queue (`ai-interact-g`, 48 hours) would
hold a GH200 for a whole working session; its access is requested for project xg25g007.

### The essential board on a MIG slice (2026-11-30) {#hopper-mig-essential}
Twelve folders (the products, softmax, layer norm, reduction, convolution, attention, vector add, scans, and the
Hopper folders `M3_bulk_copy_tma`, `C4_cluster_dsmem`, `M2_mbarrier_phases`) with `krn,krn_library` on a quarter GH200
(PBS 4339607, `debug-mig`, about 27 minutes). The Hopper folders, layer norm, reduction and vector add passed. What
failed, by cause:

1. **Overruns (38 rows).** The first is the square product's float32 row at the `kb` size: on a quarter of the GPU
   krn's float32 route at 4096 cubed (6.6 ms on a whole GH200, by `mma.sync` and `cp.async`) runs past kbench's bound of
   3 s for one timed run, and the GPU work it leaves behind makes every later row wait in `cuCtxSynchronize` past the
   same bound. A MIG slice is for the `small` class and correctness; the `kb` class needs a whole node.
2. **The four scans of `L1_scan`** (cumprod, reverse, exclusive, masked) refuse at `kb` on every target, the Mac and
   the cards included and since board 6 at least: their kernels write the whole matrix as one tile
   (`y[:, :] = x[:, :].cumsum(1)`), and the tiles pass stages that tile in shared memory ("staging needs 4294967296
   bytes"). A scan along an axis of a whole-tensor tile must map its rows across blocks; a planned-tile task, not a
   Hopper one. **Built 2026-11-30**: the IL's `rows` step (`il/passes/rows.py`, after `constants`) turns a kernel of
   one block whose tiles all hold one matrix larger than a block's shared memory, and whose every operation keeps a row
   to itself (maps, whole loads and stores, flips and scans along the columns), into a loop over the rows; a flip on
   both sides of a scan becomes the scan the other way. `chunks` then puts the rows on the grid and cuts a scanned row
   into chunks small enough to stage in half the block's shared memory (`_staged`), whatever the rows fill. On the M4
   Pro the four forms and L1_089's `cumsum` build at `mid` and `kb` (32768 rows, 8 chunks of 4096, 2 phases) and match
   NumPy at 64 by 32768 and 5 by 40001; L1_089 built on the cards only through the old printer before.
3. **The library's fp8 product at the `small` size**: cuBLASLt has no algorithm for that shape and krn's own library
   kernel (`matmul_epilogue`) takes no fp8, so `lib.matmul` has no candidate; the native fp8 kernel should be one.
4. **A convolution through cuDNN** failed its algorithm choice for lack of device memory (24 GB on the slice), and a
   later one raised a `KeyError` for a plan the interrupted call never stored.

On a whole node (PBS 4339592, `debug-g`, 2026-11-30) the same folders left 14 failures: 9 overruns of the 3 s run at
`kb` (the products L1_003, L1_006 and L1_011, which have no Hopper route yet, four convolutions and the attention's two
rows), the four scans above, and the library's fp8 product at `small`.
