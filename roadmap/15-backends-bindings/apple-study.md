# Apple: memory latency without an asynchronous copy, the M5 matrix units and the Neural Engine (study, 2026-11-30)

The owner asked on 2026-11-30: "Study the mac latest features and what exactly people do to circumvent this
limitation. We also had studied that using the Neural Engine (NPU) in mac could benefit some sizes of matmul, how can we
leverage something like that?" The limitation is that an Apple GPU has no asynchronous copy from device memory into
threadgroup memory, so krn's ring of stages (`cp.async` on NVIDIA) does not exist there and a product on the M4 Pro
runs one step at a time. This page holds what the public record and our own measurements say, and the items it opens.

## The asynchronous copy is gone {#apple-study-async}

Apple GPUs from the M1 had a copy engine, reached only through an undocumented intrinsic
(`__metal_simdgroup_async_copy_2d`, the AIR call `air.simdgroup_async_copy_2d`) that Metal Flash Attention, early MLX
steel and the 0xekez/metal-matmul essay declared by hand with `__asm` linkage. One simdgroup issued the copy for the
whole threadgroup and waited on an event, the same shape as NVIDIA's TMA. Metal Flash Attention's generated headers
document an M1-era hardware bug: an async copy whose result is never read hangs the GPU until a reboot.

The Metal 4 compiler of macOS 26 refuses every `__asm("air.*")` declaration (`illegal string literal in 'asm'`), and the
m5-gemm port records that its LLVM IR workarounds crash the backend compiler. Nothing public replaces the intrinsic
(Exorust/metalworking, `glossary/kernels/gemm-async-ghost.md`, read 2026-11-30). krn prints AIR itself rather than
going through the Metal Shading Language frontend, so the frontend's refusal does not reach it, but the backend crash
was reported on that same IR path, and an undocumented engine with a known hang is not one krn should lean on. It stays
a probe (#apple-async-probe), not a plan.

## What people do instead {#apple-study-instead}

Everyone now hides the latency with the same threads that compute:

1. **Double buffering through instruction-level parallelism.** Two threadgroup slots, a prologue that loads the first
   tile, and one barrier a step: each step issues the next tile's loads into registers, multiplies from the current
   slot while those loads travel, then stores the registers into the other slot. There is no true overlap of copy and
   compute; the scheduler interleaves independent loads and multiply-adds. On an M5 Max in fp32 (yaroslavvb/m5-gemm,
   `sync_copy_db.metal`): 10.7 TFLOP/s against 3.3 single-buffered at 1024², 9.0 against 7.7 at 2048², 13.1 against
   13.5 at 4096², 12.7 against 13.0 at 8192². It wins where latency dominates and loses a little where the simpler
   loop unrolls better.
2. **Occupancy.** MLX's steel GEMM (`steel/gemm/loader.h`, `mma.h`) does not double buffer: its `BlockLoader` copies a
   tile with plain vector loads, then two barriers frame the simdgroup-matrix products, and many resident threadgroups
   hide the wait. MLX picks the tile per shape.
3. **Register read-ahead with no threadgroup memory**, for loops that feed no product. krn already does this
   (`in_flight`): every tile of a pass is loaded before any is read. The M4 Pro measurement below says how far ahead
   pays.

What this means for krn: a product on an Apple GPU can take a ring whose stages are filled by plain loads into
registers and stored to the next slot after the step's product, the m5-gemm shape. That is #apple-register-ring.

### Measured: how far ahead a loop with no product should read on the M4 Pro {#apple-study-ahead}

The library's middle-axis softmax (64 by 64 tiles a step) and cumsum (1 by 64 tiles a step) of float32, at each stage
count, in microseconds (best mean of five batches, `krn/krn.py/evidence/sweeps/stages/2026-11-30/`):

| stages | softmax 4×2048×1024 | softmax 16×8192×1024 | cumsum 4×2048×1024 | cumsum 16×8192×1024 |
|---:|---:|---:|---:|---:|
| 1 | **1,374** | **14,885** | 625 | 13,904 |
| 2 | 1,864 | 21,278 | **614** | 12,155 |
| 4 | 2,060 | 25,485 | 637 | **11,421** |
| 8 | 2,774 | 33,565 | 620 | 15,066 |

A step of 4,096 elements loses at every count (2.3 times slower at 8); a step of 64 elements gains 18% at 4 and loses
8% at 8. The count a loop leaves to the compiler therefore follows the elements a step loads, not one constant
(#stages-by-elements in `05-profiling/product-schedules.md`).

## The M5's matrix units and the Metal 4 tensor API {#apple-study-m5}

The M5 generation puts a Neural Accelerator in every GPU core, a matrix engine in the role of NVIDIA's tensor cores,
reached through Metal 4: a first-class `MTLTensor` resource in device or threadgroup memory, and the Metal Performance
Primitives library's `mpp::tensor_ops::matmul2d`, issued at simdgroup or threadgroup scope into a cooperative tensor
whose elements live in the threads' registers and stay resident across the reduction loop (`-std=metal4.0`). Operands
may stream straight from device memory or be staged in threadgroup memory. BaseRT (arXiv 2607.19438) routes prompt
GEMMs and prefill attention through it and leads MLX by up to 2.1 times on prompt processing; MLX has its own kernels
for it (`steel/attn/nax.h`, the NAX path). The M4 Pro has no Neural Accelerators: there `matmul2d` compiles to the
simdgroup matrix it already has, which krn already reaches.

For krn the route has two obstacles. The fleet has no M5 (the owner's decision), and MPP is a header library of Metal
Shading Language templates, so krn would print the AIR those templates lower to, which Apple does not document. The
way to learn that AIR without writing MSL ourselves is the exception the owner made for CUDA headers ("it is fine to
write C++ if it is just calling a function like __nv_exp2"): a one-line wrapper that only calls `matmul2d`, compiled by
Apple's toolchain and read back. That exception covers NVIDIA's headers today, so extending it to Apple's is the
owner's call (#apple-m5-tensor).

## The Neural Engine {#apple-study-npu}

The Neural Engine is a fixed-function fp16 matrix accelerator reached only through private APIs (`_ANEClient`,
`_ANECompiler`, `_ANEInMemoryModelDescriptor`): a MIL program, compiled and loaded in memory, evaluated on IOSurface
buffers. maderix/ANE trains a transformer forward and backward on an M4 this way, and Bryngelson's reverse-engineered
guide (arXiv 2606.22283, 2026) gives its limits: an fp16 datapath end to end (fp32 and bf16 annotations compile but do
not widen the arithmetic); program inputs in fp16 or uint8, weights also in int8, uint8, int4, uint4 and, past the M1,
e4m3; a dispatch floor near 0.23 ms an evaluation on the M1 and 0.11 ms on the M5; about 128 loaded programs a process
and 127 requests in flight a program; tensors up to 16,384 wide and high (65,536 on the M5); a matmul written as a 1×1
convolution or the backend's `matmul`; weights compiled into the program as constants or passed at run time, with
run-time-weight convolution past batch 1 failing to compile; two streams overlapped in one process unsound on the M1.

Our own sweep on the M4 Pro, C = A·B in fp16 with A compiled into the program as a constant and B read from an IOSurface
the GPU also maps, against MPS on the GPU, step time medians (`research/backend-study/ane/probe_split.py`,
`krn/krn.py/evidence/npu/2026-11-30/`):

| size | GPU (MPS) | NPU alone | best split (NPU share) |
|---:|---:|---:|---:|
| 512³ | 0.67 TFLOP/s | 1.70 | 1.94 (0.625) |
| 1024³ | 4.11 | **10.11** | the NPU alone |
| 2048³ | 5.62 | 14.03 | **18.07** (0.75) |
| 4096³ | 6.02 | 8.26 | 13.13 (0.625) |

krn's own float16 product on this GPU reaches 5.2 TFLOP/s at 4096³ (`05-profiling/product-schedules.md`). So the
Neural Engine is 2.5 times the GPU at 1024³ and 2048³, and a split of the rows between both devices adds another 30%
at 2048³ and 60% at 4096³, where the engine alone falls off. Even 512³ goes 2.5 times faster on the engine; below
that its dispatch floor of about 0.1 ms a call must start to dominate, unmeasured so far.

How krn uses it, in the order the dependencies allow:

1. **A route of `@` on the host** (#apple-npu-route). `@` already picks the fastest correct route per device, dtypes and
   size class and caches the measurement (CONTRIBUTING rule 52); the Neural Engine becomes one more route of a host
   product on an Apple machine, admitted only for float16 operands and a float16 result, since it multiplies in fp16
   and a float32 product routed there would silently change precision. A constant operand (a weight) is compiled into
   the program once and the program is cached by shape and weight; a product of two run-time operands takes the
   backend `matmul` form, measured separately, since the guide reports compile failures for run-time weights past batch
   1. The 128-program cap is counted, and the oldest program is unloaded past it.
2. **A split** (#apple-split): the output rows are cut between the GPU and the Neural Engine at a measured fraction, both
   reading one IOSurface-backed buffer with no copy (#apple-shared-alloc), the GPU's part committed first and the
   engine's evaluated while it runs. The fraction is measured per size class (0.75 at 2048³, 0.625 at 4096³ above).
3. **Inside a kernel it does not fit**: the engine runs whole programs from the host, at 0.1 to 0.2 ms each, so a krn
   kernel cannot call it from device code. It serves host-level products and graphs, not tiles.

## Items {#apple-study-items}

- #apple-register-ring: a product's ring on a target with no asynchronous copy, filled by plain loads into registers
  stored to the next slot after the step's product; measured against the plain loop on the M4 Pro over the product sweep
  before it becomes the choice of a loop that leaves `stages` out.
- #apple-async-probe: one probe of `air.simdgroup_async_copy_2d` from krn's printed AIR on the M4 Pro and macOS 26,
  recording whether the backend accepts it; no route is built on it.
- #apple-m5-tensor: the Metal 4 tensor route for the M5's Neural Accelerators, waiting on an M5 in the fleet and on the
  owner's word about a one-line wrapper of `matmul2d`.
- #apple-npu-route and #apple-split (in `apple.md`) now carry the measured sizes above.
