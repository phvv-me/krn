# Hardware bring-up

23 Dec 2026. Check leases via `mb host list --facts` and `mb job list`.
One benchmark per machine. Select the RTX 3090 by UUID.

Work runs on ymir, odin, loki and thor; the Mac mini only for quick checks, and a GH200 while the
owner's Miyabi login is open (owner, December 22). Loki was Crimson and odin was pedro-cvlab: older
pages name them so, and no other machine of those names exists.

| Place | Observed | Next proof |
|---|---|---|
| Local M4 Pro | Metal works. The small softmax screen covered FP32, FP16 and BF16. | Confirm with independent order and a held-out ladder. |
| ymir M5 Ultra | Mac Studio, Apple family 10 (the M5 is Apple10, not apple11), 96 GiB, target `apple_m5`. L1_convolution swapped the machine to a standstill: four retention leaks, fixed ([below](#retention-on-ymir)); the folder then passed 108, skipped 123. | Time the board families against the M4 Pro; run `test_retention.py` on every card. |
| Odin and Loki | RTX 4090, 5080 and 3090 ran the sparse probes. Job 1987 on odin led 49/49 CSR matmuls and 24/49 attention cases per GPU. | Profile 64–128 slots. Check all devices against the allocation. |
| Loki R9700 | PCI 1002:7551, amdgpu, gfx1201, HIP 7, COMGR 3, HSA and render access. HIP ran all 28 FP32 observations. AMD's math library is linked (Dec 23). | Print products on its WMMA unit; record graphs. |
| Loki Arc Pro B70 | 8086:e223, xe. Runs the integration tests. Two faults took it down: its GuC firmware stopped answering (Dec 11 to 18), and it did not wake from PCIe power saving (Dec 21, the host hung). A udev rule keeps it awake; nothing addresses the first. | `mb host upkeep loki` for the watchdog. If the GuC stops again, save `journalctl -k -b` before the reboot. |
| Thor | Jobs 45–46 passed, 51 tested both product orders and 107–108 verified the first SMEM/TMEM attention kernel on sm_110a. | 114–117 passed vector loads and PV. Jagged TMEM passed replay and partial tiles. 131 verified thresholds. Close the varlen gap. |
| Miyabi | GPU nodes run an HPC Challenge, then maintenance, until Dec 23 22:00 JST. Three GH200 jobs wait there: `krn-gh200-tests`, `-libraries`, `-board`. GH200 adopts rules (`facts/constants.py`). | New arch: `tests/hardware/adopt.py`, then race. |

## Thor access

Its r8126 network card stopped answering on Dec 14, 17 and 24, a JetPack fault
([N10](../docs/upstream-bugs.md#upstream-nv)); the host ran on, offline. `mb host upkeep --on thor`
installs the watch that prevents it and brings a lost card back.

Check `mb host list thor --facts` and
`mb proc timeout 20 ssh thor 'uptime; nvidia-smi -L; pueue status'`.


## Retention on ymir

Dec 21. Measured with `device.resident_bytes()` (Metal's `currentAllocatedSize`) and `footprint`:

1. A kernel's recent launches kept an encoded Metal dispatch with its tensors' buffers: a
   transposed 3D convolution over six batch sizes held 11 GB. Kept launches now bind the
   device's spare buffer (`Encoded.released`, `Staged.released`).
2. Hot launches (`Placed.hots`) pinned their last call's buffers, 64 MiB a softmax. A held
   tensor's death now releases the pinned launch (`Pinned.release`).
3. MPSGraph's encode and compile autoreleased objects on threads with no pool: 385 MB a
   call. Both now run in a pool (`objc.autorelease_pool`).
4. Compiled MPSGraph executables kept about 2.8 GB a batch size; their cache is now
   bounded by bytes (`WeighedMap`, `GRAPHS_BUDGET`).

MPS also keeps its calls' working memory in a cache a timer empties in steps (5.5 GB
returned 1.2, 2.7 and 4.5 s after the last call); that is no leak. Guards: `krn.cache.clear()`
returns every `Held` cache and idle pool and waits for that release,
`tests/integration/test_retention.py` fails a family that leaves more than 32 MiB past
a trim, and kbench stops a session that holds half the device's memory between cases.

## M5 matrix units

Each M5 GPU core has a matrix unit (Apple: "Neural Accelerator"). Before the work, at 4,096 or 8,192 square,
while a test run used the same GPU, so only the ratios count:

| TOPS | M4 Pro | M5 Ultra, `a @ b` | M5 Ultra, krn's own kernel | M5 Ultra, a `matmul2d` probe |
|---|---|---|---|---|
| f16 | 6 | 120 (MPS) | 28 | 125 |
| bf16 | 6 | 97 (MPSGraph) | 29 | 122 |
| f32 | 5.5 | 26 (MPS) | 24 | 31 |
| i8 to i32 | 6 (probe) | refused | refused | 150 to 200 |

**Built, December 22.** A tile product of f16 or bf16 operands inside a kernel runs on the unit. `@` keeps its
spelling, and `explain()` prints `matmul2d`. All shapes and transposes tested are exact on integers and
within one rounding unit on reals. krn is alone on ymir in these rows:

| Product, f16 | krn's kernel before | Now | MPS |
|---|---|---|---|
| 1,024 cubed | not timed | 81 TOPS | 51 |
| 4,096 cubed | 28 TOPS | 116 | 121 |
| 8,192 cubed | 28 | 64 to 99 | 124 |
| 1,024 cubed, a stack of one | 1,551 us | 45 us | |
| 16 of 256 cubed, stacked | 553 us | 32 us | |

- `Feature.TENSOR_OPS` states the unit and the compile probe checks it. There is no new `MatrixUnit`,
  since a chip has both and f32 gains nothing per core: it stays on the 8×8 blocks.
- The unit has no AIR instruction. A kernel calls `__tensorops_impl_matmul2d_op_run_*`, which Metal links
  by its exact types when it builds the pipeline. f16, bf16 and i8 share one memory layout, f32 does not.
- It takes 32×32 parts, one for each group of 32 lanes. A kernel that names no thread count gets one
  group a part. The unit reads operands where they lie in device memory, and a clipped extent serves
  the edge of a tensor with no branch and no copy.
- Taking it needs proof that a tile starts inside its tensor. The pass now bounds a start from below,
  which reads a rounded-up count and an unsigned remainder.
- Apple's GPUs raise their clock with load, from 338 to 1,620 MHz on the M5. A batch of 1 ms reads up to
  3.5× slow and one of 10 ms up to 12%, so the route sweep and the board time batches of 20 ms.
- Waiting costs more than arithmetic: a 1,024 cubed f16 product takes 206 us with a wait and 23 us queued.
- The route table names the fastest body in 89% of the products swept on the M5 and 93% on the M4 Pro.

The same work showed that stacked products were slow on every GPU: a 16×16 tile kept them off the matrix
units. A 32×32 tile takes one 1,024 cubed f16 product from 9.1 to 0.66 ms on the M4 Pro (timed while its suite
ran) and from 559 to 50 us on the RTX 5080, where cuBLAS stays the default.

**Attention in one kernel, December 23.** Both products run on the unit, in 32×32 tiles that several groups of 32
lanes of one block share. f16 on ymir, 2 heads of 64 features, GPU us: 100 queries and keys 5.2 (torch 12.3), 10,000
448 to 533 (MLX 652, MPSGraph 571). f32 stays on the shader cores: 10,000 in 1,825 (MPSGraph 2,409). MLX takes 1,090
there, with about 10 right bits.

Four compiler changes did it. The second and the fourth reach every target:

- The unit also reads an operand from block-shared memory, so a computed tile such as the softmax weights
  can enter a product. Until then that product fell back to 8×8 blocks.
- A tile whose rows are folded is held in whole rows, one lane each, when the rows divide over the lanes. The
  row maximum and sum then need no exchange between lanes (`il/passes/owned.py`).
- A running sum stays in the unit when its rows are scaled between two products.
- A loop start is proven inside the tensor from its terms, not only when it is a constant.

A causal call multiplies the diagonal tile with V's values that are not finite cleared, and adds those apart.

**Schedules, December 23.** Attention is cut by [the price of a launch](../docs/guide.md#schedules-from-a-devices-numbers)
from the chip's measured numbers, with no rule for the M5 or the M4 Pro.

**Neural Engine, December 22.** One f16 product shared by the GPU and the engine, against MPS alone, each
call waited for:

| Product | M4 Pro, one engine | M5 Ultra, two engines |
|---|---|---|
| 1,024 cubed | 1.85× | 0.70× |
| 2,048 cubed | 2.28× | 0.86× |
| 4,096 cubed | 2.22× | 1.16× |
| 8,192 cubed | 1.49× | 1.03× |

An engine gives about 17 TFLOP/s on both chips. The GPU gives 6 on the M4 Pro and 95 to 123 on the M5 Ultra,
where the split also waits on the host and loses to queued MPS below 8,192 cubed. The engines do 1.35 to 2×
more work a joule at a fourth to a sixth of the speed. They round a product to a multiple of 2^-16, so they run by
name only: `npu.matmul` and `dispatch.mode="npu"`. Left, by worth: projections with fixed i8 weights
(34 TOPS, at most 27% more on prefill), events shared with the GPU (at most 20% from 4,096 cubed), a power of
two that scales small operands.

**Left** (`apple-m5-tensor`), each step timed on ymir alone against MPS:

1. Arrays past the chip's cache: an M5 Ultra's memory stays at a third of its speed (360 of 1,100 GB/s) while the CPU
   idles and threads read 1 to 4 neighbouring values. Reads of 8 or more wake it, and so does one CPU core that reads
   beside the GPU. 32 bytes an access halved f16 normalizations of long rows. f32 ones also need rows cut into blocks
   of 65,536 values (58 to 82 ms, then 26 to 29), which costs f16 10%. Find what else wakes the memory, then time the
   board with it awake for every language, since a cell's time now depends on the state it met.
2. Very large and unaligned products are explained and left alone, since `a @ b` already calls MPS there:
   - With both sides and k above 4,096, the blocks in flight seem to read more of `b` than the cache holds.
     Launching the result in windows of 4,096 by 4,096 takes krn's kernel from 64 to 99 TOPS, a spread between
     runs, to 114 to 116 at 8,192 cubed, and from 47 to 58 to 111 at 12,288. MPS does 122 to 124. At k = 4,096 the same windows cost 7%.
   - A row of a 32-column f16 tile is one 64-byte cache line. At 5,120 cubed, rows of `a` that start off one
     take 101 to 68 TOPS, rows of `b` to 53, both to 45, and the result's cost nothing. 5,000 cubed runs
     at 60, and at 96 with its rows padded to 64 bytes. MPS does 105.
3. i8 to i32 in the library. Then i4 and i2, then fp8, fp4 and E8M0 scales (macOS 27), each admitted only
   where its time shows the unit and not emulation.
4. MLX 0.33 uses the units, and its f32 products then miss the board's error bound in 18 cells where krn passes.

## AMD and Intel

Use the [read-only probe](../tests/hardware/vendor_probe.py) on Linux in the frozen krn
environment. It checks LLVM targets and runtime counts. Run before installing packages.
On Ubuntu 26.04 the observed AMD stack includes libamdhip64-7, libamd-comgr3,
libhsa-runtime64 and rocminfo. Check access to /dev/kfd and the render nodes. Intel needs
libze1, libze-intel-gpu1, the compatible compiler libraries and access to its xe render node.
Run the Level Zero check in a separate process. A successful library load alone is insufficient.

```sh
mb job submit --on loki --name krn-vendor-probe --env krn --yes --walltime 00:03:00 -- python krn/krn.py/tests/hardware/vendor_probe.py
```

HIP and Level Zero ran the FP32 examples and the sparse tests on loki, compressed products and invalid inputs
included. Both time synchronized host calls with no cache flush. A matched 2:4 comparison
covers cuSPARSELt on every NVIDIA card. Optional library properties alone cannot establish execution.

Next on the Arc: compressed products with xe2_hpg. MX compiles offline.
Intel prefix scan needed the supported subgroup rows
and integer instruction combining before LLVM 22 SPIR-V selection. Keep code generation
at level zero for the [shared-memory issue](../docs/upstream-bugs.md).
