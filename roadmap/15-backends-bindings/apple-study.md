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

## The register ring, built and measured (2026-11-30) {#apple-ring-measured}

The ring of #apple-register-ring is in the matrix pass (`_register_ring`, `_register_step`, `_settle` of
`il/passes/matrix.py`). On a target with no asynchronous copy a written `stages=2` gives each operand of the product two
slots in the type the product computes in; a step loads the next step's tiles into registers (the last step loads its
own again, so no load leaves the tensor), multiplies from its slot, converts and stores the registers into the other
slot and synchronizes the block once. It is correct: the same product as the plain loop to 6.6e-7 of the largest entry,
for float16 and float32 and ragged edges, and a count above 2 is refused by name.

It is slower than the plain loop at every schedule. Float16, M4 Pro, 128 threads, a ring against the plain loop of the
same tile and step, in microseconds (best mean of five batches,
`krn/krn.py/evidence/apple-matmul/2026-11-30/ring1.jsonl`):

| shape | tile, step | plain | ring | ring against plain |
|---|---|---:|---:|---:|
| 1024³ | 64x64, 32 | 448 | 548 | 0.82 |
| 1024³ | 64x64, 16 | 454 | 619 | 0.73 |
| 1024³ | 128x128, 16 | 663 | 774 | 0.86 |
| 4096³ | 64x64, 32 | 26,259 | 34,113 | 0.77 |
| 4096³ | 64x64, 16 | 26,610 | 40,110 | 0.66 |
| 4096³ | 128x128, 16 | 39,138 | 47,128 | 0.83 |
| float32 1024³ | 64x64, 16 | 491 | 691 | 0.71 |

All 40 paired points are between 0.56 and 0.86 (the whole sweep is in the evidence file), so a loop that leaves
`stages` out takes the plain loop on Apple, and the ring is what a written count of 2 asks for.

The cause is not found. What was measured and does not move the plain loop (every row is a controlled change of one thing
on the same kernel, the plain loop at 1024³ and 4096³ in microseconds):

- **Bank conflicts of the stage rows.** Rows padded to the stride that puts the eight rows of an 8x8 block in different
  banks: 447 and 26,163 against 448 and 26,259.
- **Unoptimized AIR.** krn prints AIR text and `metal-as` and `metallib` run no optimizer; `metal-opt --O2` between them
  shrinks the module by a quarter (2,719 to 1,986 lines of one product) and the time stays: 446 and 26,130. The device
  compiler already optimizes what it is given.
- **Alignment of the global vector loads.** They are printed `align 2` after a run-time check that the run starts on 16
  bytes; `align 16` gives 444 and 25,960.
- **Memory traffic.** A stand-in that loads the same tile every step, so the operands stay in cache: 25,749 against
  26,237 microseconds at 4096³.
- **The schedule.** Tiles of 32x32 to 128x128, 64 to 256 threads and K steps of 16 to 64 at 2048³ all land between 5.0
  and 5.2 TFLOP/s (a K step of 64 is the slowest, 3,578 against 3,308 microseconds), and the sweep over all sizes
  ([product-schedules](../05-profiling/product-schedules.md#apple-schedules)) finds the best block within 2% of the
  64 by 64 block with a K step of 16 and 128 threads at every size from 512³ up.
- **The fragment type.** Converting float16 operands to float32 fragments, as MLX does, is slower (4.2 to 4.65
  TFLOP/s).

MLX and MPS reach 6.05 TFLOP/s on the same machine with the same structure of two barriers a step and no ring, so the
loop has about 15% left that none of the above explains. The next measurement is the GPU's own instruction trace
(`applegpu-nt` and `metal-objdump` ship in the Metal toolchain and take a pipeline's configuration).

## The Neural Engine route, built and measured (2026-11-30) {#apple-npu-built}

`krn.lang.apple.npu` compiles a float16 product to MIL (`matmul` of `[1, m, k]` by `[1, k, n]`, both inputs of the
program), loads it through `_ANEInMemoryModel`, keeps at most 100 programs loaded (the oldest is unloaded past that) and
evaluates it on IOSurfaces. Three measurements decided its shape:

1. **A run-time operand costs speed, not compile time.** The program of a product compiles in 0.02 to 0.35 s whatever
   the shape. A constant operand (the study's 1x1 convolution with the weights in the program) reached 10.1 TFLOP/s at
   1024³; the `matmul` of two inputs reaches 4.2 to 6.3 there and 9.7 to 9.9 at 2048³, 8.0 at 4096³ and 4.0 at 8192³ (the
   evaluation alone, `krn/krn.py/evidence/apple-matmul/2026-11-30/`). The convolution with its weights as a program input
   compiles and then fails to evaluate: the engine lays a weight of one element a row out in 64-byte planes, so a
   2048 by 2048 weight would take 268 MB. A product of two run-time matrices therefore takes `matmul`, and a constant
   weight compiled into a convolution stays a faster form for a later item.
2. **The engine reads a krn tensor in place.** An IOSurface made with the `IOSurfaceAddress` property wraps the pages of a
   Metal buffer, so the matrices of a call are never copied: 2048³ takes 1.72 ms in place against 2.30 ms with the
   operands copied into the program's own surfaces (4096³: 17.1 against 19.0; 8192 by 1024 by 1024: 1.57 against 2.17).
   A buffer that does not start on a page, a view, a strided or transposed matrix, or one whose row is not a multiple of
   32 elements is refused by name, and the next route takes the product.
3. **It accumulates beyond float16.** Positive operands over k = 8192, whose float16 accumulation would lose most of
   the sum: the largest relative error is 4.72e-4 on MPS and 4.72e-4 on the engine, the rounding of a float16 result.

The engine's rate depends on the right operand: 8.0 TFLOP/s at 4096 by 4096 whatever the rows (256 to 4,096 of them:
7.15 to 8.02), 4.0 at 8192 by 8192 (4.00 to 4.06), 4.4 when the right operand has 256 columns, about 10 to 11 up to
2048 by 2048, and a program costs about 0.12 ms whatever its size. Splitting the output rows between the engine and
MPS, which run at the same time (the GPU's command buffer is committed first, then the engine's evaluation blocks the
host), the best share of the rows each takes the engine, in microseconds against MPS alone (best mean of the steady
batches, `.../split1.jsonl`):

| shape | MPS alone | engine alone | best split (rows of the engine) | split against MPS |
|---|---:|---:|---:|---:|
| 512³ | 86 | 175 | none | 1.00 |
| 1024³ | 370 | 341 | the engine alone | 1.08 |
| 1536³ | 1,215 | 881 | 732 (0.625) | 1.66 |
| 2048³ | 2,837 | 1,795 | 1,267 (0.625) | 2.24 |
| 3072³ | 9,776 | 7,517 | 4,880 (0.625) | 2.00 |
| 4096³ | 22,617 | 17,265 | 10,945 (0.625) | 2.07 |
| 8192³ | 180,766 | 276,352 | 111,628 (0.375) | 1.62 |
| 4096 by 4096 by 256 | 1,463 | 1,955 | 1,134 (0.375) | 1.29 |
| 256 by 4096 by 4096 | 1,463 | 1,253 | 955 (0.5) | 1.53 |
| 8192 by 1024 by 1024 | 2,828 | 1,660 | 1,256 (0.625) | 2.25 |

No split at 1024³ (2.1 GFLOP) beat the engine alone: the seven it tried took 370 to 849 microseconds. `npu.rows_of`
chooses the rows from a model of the two devices (`NPU_LATENCY`, the rates by right operand, `GPU_RATE`,
`SPLIT_LATENCY` and a floor below which the product stays on one device). Its share of the rows against the measured best
of the table: 1.0 and 1.0 at 1024³, 0.56 and 0.625 at 1536³ and 3072³, 0.61 and 0.625 at 2048³, 0.57 and 0.625 at
4096³, 0.40 and 0.375 at 8192³, 0.375 and 0.375 at 4096 by 4096 by 256, 0.5 and 0.5 at 256 by 4096 by 4096, 0.61 and
0.625 at 8192 by 1024 by 1024, and none at 512³. The measured shares are not a table in the code: the model carries
them, so a shape that was not measured gets a share too, and an engine or a GPU that is slower or faster changes four
constants, not ten rows.

## bfloat16 on the matrix unit (2026-11-30) {#apple-bf16-unit}

The simdgroup matrix of the M4 takes bfloat16 operands as it takes float16 (`air.simdgroup_matrix_8x8_load.v64bf16.p3bf16`
and `air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64bf16.v64bf16.v64f32`, found by trying the names of
`simdgroup_bfloat8x8`: the pipeline builds and the product is right to 1.9e-6 at 4096³). krn converted bfloat16 tiles to
float32 as it staged them, twice the shared bytes; the unit now takes them as stored. bfloat16 at 4096³ goes from 3.6 to
5.27 TFLOP/s (float16: 5.23), and 1024³ from 3.5 to 4.80 (`.../bf16native.jsonl`).

## A float16 or bfloat16 output cost 12% of the product (2026-11-30) {#apple-narrow-output}

The leaderboard's written kernel (64 by 64 tiles, float16 in and out) ran at 4.6 TFLOP/s while the sweep's best was 5.2,
and the difference was the type of the output: the sweep stores float32. A float32 accumulator tile that leaves into a
float16 tensor went through a 16 KB product tile in shared memory (the finding 8 of `product-schedules.md`), and that
allocation holds a core to one block of 128 threads. Each group of lanes now takes its blocks through its own 256-byte
scratch block and converts the elements it holds as it stores them (`_leave` with a `target` type), where the conversion
the capture writes as a tile cast before the store is absorbed into the store. 4096³, 64 by 64 tiles, K step 16, in
microseconds (`.../probe_out`, best mean of five batches): float32 out 26,511, float16 out 29,679 before and 26,575
after, bfloat16 out 29,692 before and 26,571 after (step 32: 35,129 before and 26,317 after, since the tile of that step
no longer enters the shared bytes at all). The cards' `ldmatrix` route had the same tile and the same finding, and the
card round of the same day solved it its own way: the fragment store converts as it stores (`nv.mma_store_c`). The two
stores coexist in the matrix pass: the fact `converting_store` is true for both vendors (the cast folds into the store
and the tile of float32 leaves the shared bytes), and `fragment_converts` is true for the cards only (the fragment store
takes a float16 or bfloat16 pointer; on the Apple GPU a fragment store takes float32, so each group converts through
its scratch block).

## What the host `@` costs below 1024³, and the plan that removes it (2026-11-30) {#apple-host-cost}

At 256³ a product takes the GPU 10 microseconds, and a call of `lib.matmul` took 88 before this day (the host time of
300 calls, route MPS; `probe_overhead`). What was measured and changed, in the order of its effect on the float16
product at 256³ (microseconds a call, best mean of five batches, `krn/krn.py/evidence/apple-matmul/2026-11-30-plans/`):

- **The MPS kernel was built again for each call**: 88 to 69. It is made once for each shape, type, transposition and
  thread (MPS kernels are not made to encode on two at once).
- **The host `@` is one `General`** (`#apple-general-tools`): its first call of a problem class measures the bodies,
  and a call after it, on the body that won, takes 51 to 54.
- **A tensor of one element costs a launch 15 microseconds.** The epilogue kernel of our product takes a bias, and a
  product with none passed a new tensor of one element each call: the same kernel launched with such a tensor takes 32
  to 44 microseconds at 256³, and 16 with one of 4,096 elements. The empty bias is made once for each device and type,
  in a tensor of 4,096. The cause is not found: the one element tensor has no offset into a shared buffer (it has a buffer
  of its own, 2 bytes) and the launch binds it as it binds any other.
- **MPS encodes into the device's open command buffer** with the kernels around it, one commit for 64 kernels, where a
  vendor kernel took a command buffer and a commit of its own: a plan of the MPS product at 256³ from 35 to 25.
- **A plan holds what a call builds**: the MPS kernel and the three matrices over the buffers, the compiled graph and
  its tensor data, the engine's program and surfaces, our kernel's tiling and launch geometry. `lib.plan_matmul(a, b)`
  chooses the body by timing each body's prepared run.

| float16, microseconds a product | raw MPS | MLX | torch | `@` before | `@` call | plan |
|---|---:|---:|---:|---:|---:|---:|
| 256 cubed | 35 | 24 | 25 | 74 | 54 | 21 (15 to 18 when quiet), our kernel |
| 512 cubed | 52 | 75 | 65 | 74 | 69 | 53, MPS |
| 1024 cubed | 368 | 380 | 380 | 351 | 358 | 299, the engine |

The plan of the 256³ product is our kernel with a 32 by 32 block, which a launch costs 15 microseconds and which no
vendor call reaches (MPS 35, torch 25, MLX 24). At 512³ the plan is MPS itself, 53 against 52: the kernel is 3.8
TFLOP/s there and MPS 5.2, so the cell ties MPS and beats MLX and torch by 1.2 to 1.4 times. A call of the same product
costs 51 to 54 against the plan's 15 to 21 at 256³: the difference is the work a call does each time and a plan does once (the
problem made, resolved and keyed, the stream and operands looked up, the General's table), which was not itemized.

The timing a `General` does for the first call of a problem class is a steady-state one, since a first estimate of 5
to 10 microseconds a call is mostly the wait that ends it: one run with a wait sizes the batch (256 calls for a body
under a millisecond), the first 48 calls are not counted (MPSGraph's take about 40 to settle: 281, 265, 260, 264, 239
then 111 microseconds a call at 512³ in batches of eight), and a batch of 256 and one of 1,024 calls give the time of a
call as their difference over the 768 extra, which leaves out the wait. A body that comes first in the order of the
bodies wins unless a later one is 5% faster.

## The graph tool, measured (2026-11-30) {#apple-graph-measured}

`krn.lib.graph` (`#apple-general-tools`) on the M4 Pro, float16, microseconds a run of the compiled graph as a plan
(`krn/krn.py/evidence/apple-matmul/2026-11-30-plans/graph-*.log`). The pins `ours`, `mpsgraph` and `npu` run one body
each; with `ours` pinned the replay's product is our kernel too, and unpinned the replay takes the fastest product
(`lib.matmul`), which is why the unpinned portable body can beat both pins.

| graph | size | krn's operations (pinned) | MPSGraph | Neural Engine | the body a call keeps |
|---|---|---:|---:|---:|---|
| `gelu(x @ w + r)` | 1024³ | 1,155 | 379 | 388 | MPSGraph |
| `gelu(x @ w + r)` | 2048³ | 5,985 | 5,339 | 2,001 | the engine |
| `softmax(x @ k^T)` | 1024³ | 887 | 926 | 535 | the engine |
| `softmax(x @ k^T)` | 2048³ | 4,517 | 6,134 | 2,526 | the engine |
| `gelu((x @ w).bias(b))` | 1024³ | 1,035 | 377 | refused: the bias is 2 KB, off a page | MPSGraph |
| `gelu((x @ w).bias(b))` | 2048³ | 5,670 | 5,341 | refused: the same | the portable body, 3,738 (MPS's product, then krn's two kernels) |

The engine takes the residual block and the scores whole and runs them 2.7 and 2.4 times as fast as MPSGraph at 2048³:
the elementwise work stays on chip beside the product, where MPSGraph's add and gelu (an erf composed of five operations) cost
2.5 milliseconds of its 5.3, over the product's 2.8. Its results are float16 end to end, twice the error of MPSGraph's (2.7e-3 against
1.2e-3 of the largest entry at 2048³), which is what a `General` of float16 graphs does not hide: the pin names the
body, and the graph makes no bit guarantee. A reduction leaves a vector too small to stand on a page, and so does a
bias, which the engine cannot read: the body that refuses says so, and the next takes the graph.

## What the 13 to 19% of the written kernel is not (2026-11-30) {#apple-trace}

The written kernel runs 5.24 TFLOP/s at 4096³ in float16 against MLX's and MPS's 6.05 (14% longer, `#apple-matmul-table`).
The native code was not read: `applegpu-nt` (the AIR native translator, `-S` emits assembly) refused krn's metallib ("cannot
parse"), so the comparison is of the AIR of MLX's
`steel_gemm_fused_nn_float16_float16_bm64_bn64_bk16_wm2_wn2` (`metal-objdump --disassemble` of `mlx.metallib` prints every
module as LLVM IR) against krn's, and of the pipelines the GPU's compiler made of both. The same block, 64 by 64, 16 of
K, 128 threads, as ours. What MLX's kernel does, read from its AIR:
- its fragments are float32: the tile is staged as float16 in threadgroup memory, each lane loads its two elements of a
  fragment as scalar halves, extends them (`fpext`) and inserts them into a `<64 x float>`, and the multiply is
  `simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32`. No `simdgroup_matrix_8x8_load` is called;
- it walks the fragments of a row in a serpentine order (`select(row is even, j, 3 - j)`);
- it declares `air.max_work_group_size` 128, so the pipeline's `maxTotalThreadsPerThreadgroup` is 128 and its static
  threadgroup memory 5,376 bytes; ours are 1,024 and 5,120.

Each, tried on the written kernel at 4096³ (the pipeline of the product, one change a run, best mean of five batches,
microseconds):
- **the pipeline's indirect command buffer support** (krn sets it so that a graph can encode a kernel): 26,242 with it
  and 26,205 without;
- **the thread bound declared** (`air.max_work_group_size` 128, so the compiler may allocate registers for 128 threads):
  26,246 and 26,232 against 26,240 unbounded;
- **the serpentine order of the multiplies**: 26,210 and 26,204 against 26,240;
- the earlier ones (`#apple-ring-measured`): the stage rows' padding, the optimizer, the load alignment, the memory
  traffic, the schedule, float32 fragments.

None moves it. The remaining differences are the loader's (MLX's `BlockLoader` loads and stores its tiles with the
thread layout of its own) and what the native compiler does with scalar loads and `fpext` against the matrix load
intrinsic. The next measurement is the native code itself, which needs the translator's build script or Xcode's GPU
capture, neither of which a command line here reaches.

## Items {#apple-study-items}

- #apple-register-ring: built and measured above: slower than the plain loop at every schedule, so only a written
  `stages=2` takes it.
- #apple-async-probe: one probe of `air.simdgroup_async_copy_2d` from krn's printed AIR on the M4 Pro and macOS 26,
  recording whether the backend accepts it; no route is built on it.
- #apple-m5-tensor: the Metal 4 tensor route for the M5's Neural Accelerators, waiting on an M5 in the fleet and on the
  owner's word about a one-line wrapper of `matmul2d`.
- #apple-npu-route and #apple-split (in `apple.md`) now carry the measured sizes above.
