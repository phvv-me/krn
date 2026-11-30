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

## How it is tested {#hopper-testing}
krn has no Hopper card of its own; the GH200s are on Miyabi-G. Correctness runs on a MIG slice (`debug-mig`, a quarter
GPU, starts at once on a crowded day), timing on a whole node (`debug-g` for 30 minutes or the interactive line on
`interact-g` for 2 hours), never `short-g` or `regular-g` for a quick check: on 2026-11-30 `short-g` estimated an 11-hour
wait and `debug-g` 3 hours while `debug-mig` started a job at once. The AI agent queue (`ai-interact-g`, 48 hours) would
hold a GH200 for a whole working session; its access is requested for project xg25g007.
