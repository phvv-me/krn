# Tensor memory and tcgen05 in krn: a study

Written 2026-12-09 for roadmap item `#hw-thor`. It reads the PTX ISA 9.5, TLX, Tilus, CuTe DSL and Gluon, and fits a
design to krn's matrix pass and `krn.lang.nv`. Nothing here is built. Source links are pinned to the revisions read:
TLX `b6978c8a`, Triton `a1afb13b`, Tilus `d8e6cc69`, CUTLASS `53cf432b`.

## 1. What tensor memory and tcgen05 require

The facts below come from the PTX ISA 9.5, section 9.7.18
([tensor memory](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tensor-memory)). A design that
breaks one of them gives undefined behavior, a hang or wrong numbers.

1. **Shape.** Tensor memory is 128 lanes (rows) by 512 columns of 32-bit cells per CTA on sm_100a
   ([9.7.18.1](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tensor-memory)). Table 58 gives the
   same 512 columns for sm_100, sm_103 and sm_110, and 576 for sm_107
   ([nCols](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-num-cols-alloc-dealloc)).
2. **Address.** A tensor memory address is 32 bits: the lane in bits 31 to 16, the column in bits 15 to 0
   ([9.7.18.1.1](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tensor-memory-addressing)).
3. **Allocation.** One warp allocates with `tcgen05.alloc`, which writes the base address into shared memory. The unit
   is 32 columns, all 128 lanes. Without `.exclusive` the count is a power of two in [32, 512]. The column count must
   not grow between two allocations of one CTA. Every allocation must be freed with `tcgen05.dealloc` before the kernel
   exits. `tcgen05.alloc` blocks until enough columns are free on the SM. After `tcgen05.relinquish_alloc_permit` the
   CTA may not allocate again. `.sync.aligned` makes the whole warp execute it, and it is undefined if any thread of
   the warp has exited
   ([9.7.18.7.1](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-instructions-tcgen05-alloc-dealloc-relinquish-alloc-permit)).
4. **Who reaches which lanes.** `tcgen05.ld` and `tcgen05.st` are warp collectives. Warp `w % 4` of a warpgroup reaches
   lanes `32 * (w % 4)` to `32 * (w % 4) + 31`, and every column. A whole warpgroup is needed to read a 128-row tile
   ([9.7.18.8.1](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-tensor-memory-ld-st-access-restrictions)).
5. **Issue.** `tcgen05.mma`, `.cp`, `.shift` and `.commit` are issued by one thread. Alloc, dealloc and relinquish are
   issued by one warp, or one warp in each CTA of a pair
   ([9.7.18.5](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-issue-granularity)).
6. **One cta_group per kernel.** All tcgen05 instructions in a kernel use the same `.cta_group::1` or `::2`. A pair is
   two CTAs of a cluster whose ranks differ in the last bit. With `::2` both CTAs allocate and free together, and a
   dealloc ordered wrongly against a cluster barrier hangs (tables 56 and 57).
7. **Shapes.** `kind::f16` (f16 and bf16 into f32 or f16) takes M of 64 or 128 per CTA, N from 8 to 256 in steps of
   8 (16 at M = 128 in practice, per TLX's check), and K = 16. `kind::f8f6f4` takes K = 32
   ([table 48](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-matrix-shape)).
8. **Operands.** D always lives in tensor memory. A comes from shared memory or tensor memory, B from shared memory.
   Shared operands are named by a 64-bit descriptor: start address, leading and stride byte offsets (each
   `(x & 0x3FFFF) >> 4`), a fixed `0b001` in bits 46 to 48, a base offset, and the swizzle in bits 61 to 63 (0 none, 2
   for 128 bytes, 4 for 64, 6 for 32). Shape, types, transposes and negation sit in a 32-bit instruction descriptor
   (N >> 3 in bits 17 to 22, M >> 4 in bits 24 to 28)
   ([descriptors](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-matrix-descriptors)). The
   swizzle codes and the fixed bits differ from Hopper's `wgmma` descriptor, so one builder needs two encodings.
9. **Completion.** `tcgen05.mma` is asynchronous. `tcgen05.commit.mbarrier::arrive::one` makes an mbarrier arrive once
   every earlier async tcgen05 operation of that thread completes. `tcgen05.ld` is waited with `tcgen05.wait::ld`.
   Shared reads by the MMA go through the async proxy, so plain shared stores need `fence.proxy.async` before it. Work
   across threads is ordered with `tcgen05.fence::before_thread_sync` and `::after_thread_sync`; commit implies the
   first ([9.7.18.6](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-memory-consistency-model)).
10. **Targets.** `tcgen05.mma` runs on sm_100a, sm_110a (renamed from sm_101a in PTX 9.0) and the sm_100f and sm_110f
    families. `kind::i8` is arch-specific only. sm_120 and sm_121 have none, so silo's RTX 5080 and gold's GB10 cannot
    run it. The Thor is the one card we own that can.

What is special on the Thor is the rest of the machine: 20 SMs, 227 KiB of shared memory a block, and about 273 GB/s
of memory. The instruction forms, the 128 by 512 tensor memory and the descriptors are those of sm_100a. A tcgen05
product shows its gain on the Thor only at compute-bound sizes.

## 2. Four libraries side by side

Each excerpt is the main loop of a Blackwell GEMM tile of 128 rows and up to 256 columns.

**TLX** (Meta's Triton fork). Tensor memory is a storage kind of `local_alloc`, a buffered tensor with `num` copies.
There is no user alloc, dealloc or permit: upstream Triton's `TritonTensorMemoryAllocation` pass sums the live tensor
memory, rounds it to a power of two
([TensorMemoryAllocation.cpp L400-L424](https://github.com/triton-lang/triton/blob/a1afb13b3be67593717bad636d18d5ac70ecd857/lib/Dialect/TritonNvidiaGPU/Transforms/TensorMemoryAllocation.cpp#L400-L424)),
and the lowering allocates once at kernel entry, relinquishes at once and frees at exit
([nvgpu_to_llvm.mlir L82-L87](https://github.com/triton-lang/triton/blob/a1afb13b3be67593717bad636d18d5ac70ecd857/test/Conversion/nvgpu_to_llvm.mlir#L82-L87)).
I read that lowering in upstream Triton, not in the fork.
([blackwell_gemm_pipelined.py L92-L110, L142](https://github.com/facebookexperimental/triton/blob/b6978c8aec0a1629e16cbf46891d2b60ee650264/third_party/tlx/tutorials/blackwell_gemm_pipelined.py#L92-L142))

```python
buffers = tlx.local_alloc((BLOCK_SIZE_M, BLOCK_SIZE_N), tl.float32, tl.constexpr(1), tlx.storage_kind.tmem)
acc_tmem = tlx.local_view(buffers, 0)
for k in range(0, num_iter):
    tlx.barrier_wait(load_bar, phase)
    tlx.async_dot(a_k, b_k, acc_tmem, mBarriers=[dot_bar], out_dtype=tl.float32)
    ...
result = tlx.local_load(acc_tmem)
```

`async_dot` checks M in {64, 128} and N in [8, 256]
([mma_ops.py L708-L761](https://github.com/facebookexperimental/triton/blob/b6978c8aec0a1629e16cbf46891d2b60ee650264/third_party/tlx/language/tlx/mma_ops.py#L708-L761)).
Descriptors are the compiler's. `tcgen05_commit(bar, two_ctas=...)` exists apart and warns not to reuse the dot's
barrier (L1023-L1040). The warp-specialized GEMM splits producer, one-warp MMA and epilogue tasks with
`tlx.async_tasks`, double-buffers the accumulators, and passes `two_ctas=NUM_CTAS == 2` on every call
([blackwell_gemm_ws.py L1224-L1229, L899-L960](https://github.com/facebookexperimental/triton/blob/b6978c8aec0a1629e16cbf46891d2b60ee650264/third_party/tlx/tutorials/blackwell_gemm_ws.py#L1224-L1229)).
A task of fewer than 4 warps reaches only its own lanes, and `subslice(dim=0)` documents the rule
([mem_ops.py L909-L925](https://github.com/facebookexperimental/triton/blob/b6978c8aec0a1629e16cbf46891d2b60ee650264/third_party/tlx/language/tlx/mem_ops.py#L909-L925)).

**Tilus** (NVIDIA). A `TMemoryTensor` has a dtype and a shape whose first axis (32, 64 or 128) is the lane axis.
The user allocates and frees by hand, and the issuing warp is explicit
([matmul_v0.py L50-L91](https://github.com/NVIDIA/tilus/blob/d8e6cc69f88de0dfe333032b2f7d03ae122080ba/examples/blackwell_matmul/matmul_v0.py#L50-L91)):

```python
t_acc = self.tcgen05.alloc(dtype=float32, shape=[self.block_m, self.block_n])
for offset_k in range(0, k_size, self.block_k):
    ...
    with self.single_warp():
        self.tcgen05.mma(s_a, s_b.transpose(), t_acc, enable_input_d=offset_k != 0)
        self.tcgen05.commit(mbarrier=mbarriers[0])
        self.mbarrier.wait(mbarriers[0], phase=phase)
    self.sync()
r_acc = self.tcgen05.load(t_acc)
self.sync()
self.tcgen05.dealloc(t_acc)
```

The emitter rounds columns up to a power of two and refuses more than 512
([alloc.py L39-L62](https://github.com/NVIDIA/tilus/blob/d8e6cc69f88de0dfe333032b2f7d03ae122080ba/python/tilus/backends/emitters/cuda/tcgen05/alloc.py#L39-L62)).
At the end of emission it refuses a kernel that leaves a tensor unfreed, and it takes `cta_group` from `alloc` and
refuses any other value later in the kernel
([tcgen05_ctx.py L50-L76](https://github.com/NVIDIA/tilus/blob/d8e6cc69f88de0dfe333032b2f7d03ae122080ba/python/tilus/backends/contexts/tcgen05_ctx.py#L50-L76)).
`relinquish_alloc_permit` is a user call
([tcgen05.py L155-L173](https://github.com/NVIDIA/tilus/blob/d8e6cc69f88de0dfe333032b2f7d03ae122080ba/python/tilus/lang/instructions/tcgen05.py#L155-L173)),
and none of the seven Blackwell examples makes it.

**CuTe DSL** (CUTLASS Python). Everything is explicit. A `TmemAllocator` owns a shared holding word and a named
barrier; the kernel allocates, waits, retrieves a typed pointer, builds a tensor from the MMA's accumulator layout,
relinquishes after the main loop, syncs, and frees
([dense_gemm.py L566-L571, L693-L698, L806, L831-L832](https://github.com/NVIDIA/cutlass/blob/53cf432ba9159479f80a175964ba06265c1e41a7/examples/python/CuTeDSL/cute/blackwell/kernel/dense_gemm/dense_gemm.py#L566-L571)).
The product is `cute.gemm(tiled_mma, tCtAcc, tCrA[kblk_crd], tCrB[kblk_crd], tCtAcc)` with `tcgen05.Field.ACCUMULATE`
set after the first k block (L780-L784). Descriptors and the tensor-memory-to-register copy come from atoms
(`make_tmem_copy`). 2-CTA needs a second mbarrier for the joint dealloc. It is the most complete and the longest.

**Gluon** (Triton's layout-explicit dialect). `allocate_tensor_memory(dtype, shape, TensorMemoryLayout(block,
col_stride))`; the same Triton pass places it. The tutorial states the facts of section 1 in comments
([06-tcgen05.py L43-L69](https://github.com/triton-lang/triton/blob/a1afb13b3be67593717bad636d18d5ac70ecd857/python/tutorials/gluon/06-tcgen05.py#L43-L69))
and its loop is ([L318-L350](https://github.com/triton-lang/triton/blob/a1afb13b3be67593717bad636d18d5ac70ecd857/python/tutorials/gluon/06-tcgen05.py#L318-L350)):

```python
acc_tmem = allocate_tensor_memory(gl.float32, [BLOCK_M, BLOCK_N], tmem_layout)
use_acc = False
for k in range(0, K, BLOCK_K):
    ...
    tcgen05_mma(a_smem, b, acc_tmem, use_acc=use_acc)
    tcgen05_commit(mma_bar)
    mbarrier.wait(mma_bar, phase=phase)
    use_acc = True
    phase ^= 1
acc = acc_tmem.load()
```

| | TLX | Tilus | CuTe DSL | Gluon |
|---|---|---|---|---|
| Allocate | `local_alloc(..., tmem)` | `tcgen05.alloc` | `TmemAllocator.allocate` | `allocate_tensor_memory` |
| Free | compiler | `tcgen05.dealloc`, checked | `tmem.free` after a sync | compiler |
| Permit | compiler | user call | `relinquish_alloc_permit()` | compiler |
| Layout | inferred, `subslice` | shape, lane axis first | MMA atom's layout | `TensorMemoryLayout` |
| Issue | `async_dot`, compiler elects | `single_warp()` | `if warp_idx == 0` | `tcgen05_mma`, compiler elects |
| Wait | mbarriers you pass | `commit` then `mbarrier.wait` | pipeline objects | `tcgen05_commit` then wait |
| To registers | `local_load` | `tcgen05.load` | `make_tmem_copy` | `.load()` |
| 2-CTA | `two_ctas=` on each call | `cta_group=2` at alloc | `CtaGroup.TWO` | layout `two_ctas` |

## 3. What is easy and what is error-prone

- **Allocation lifetime.** Compiler-placed tensor memory (TLX, Gluon) cannot leak and cannot grow between allocations,
  because it is one allocation for the whole kernel. Over-subscription is caught late: Triton finishes the compile
  and raises in Python for the autotuner. Tilus catches a missing `dealloc`, but its check reads the emitted code,
  so a kernel that frees on one path and returns early on another still needs care. CuTe leaves all of it to the
  writer.
- **The permit.** Only CuTe and the Triton lowering relinquish. Forgetting it is harmless for one allocation;
  allocating after it is illegal. A user call adds a rule to remember and buys nothing in a one-allocation kernel.
- **Warp to lane.** Every library reads with a whole warpgroup by default. The trap is warp specialization: a 1 or
  2-warp epilogue must sit on the right warps of its warpgroup. TLX documents it; none of the four checks it before
  run time, as far as I read.
- **Descriptors.** All four build them. Writers get them wrong only when they bypass the library (raw PTX). The
  stage layout must be a swizzle the descriptor can name.
- **Barrier phases.** This is where the tutorials spend their lines: per-slot full and empty barriers, parity flips,
  a separate barrier for commit (TLX's warning, Gluon's "re-initialize it"). It is the main source of hangs.
- **2-CTA.** `cta_group` must be uniform, the leader CTA issues, both free together after a cluster barrier. TLX
  repeats a flag on every call; Tilus sets it once and enforces it, which is the safer shape.

## 4. A proposal for krn

krn's rules decide the shape: `@` is the general product and the compiler picks the route (rule 7), physical calls
live in `krn.lang.nv` and fail by name elsewhere (rules 14 and 52), layouts stay hidden but explained (principle 6),
and there is no opt-in flag (rule 6). Today `MatrixUnit` has `MMA_16X8X16` and `SIMDGROUP_8X8` only
(`src/krn/facts/targets.py`), the matrix pass routes `Dot` to `mma.sync` per warp with fragments in registers
(`_internals/il/passes/matrix.py`, `route_of`), `Feature.TENSOR_MEMORY` is set on sm_100a, sm_103a and sm_107a, and
`Space.TENSOR_MEMORY` exists in `frontend/memory.py`, `compiler/memory_model.py` and the IR grammar, with no lowering.
The sm_110a row is in the stacked `tests/hardware/thor-target.diff`, not yet in the tree.

### 4a. Logical: `@` picks tcgen05

The source does not change. Example 600's kernel runs on tensor memory on the Thor:

```python
@kernel
def matmul(a, b, bm=128, bn=256, bk=64):
    c = empty((a.shape[0], b.shape[1]), dtype=a.dtype)
    rows, cols = block.tile(bm, bn)
    acc = zeros(T.f32, bm, bn)
    for ks in pipelined(a.shape[1], bk):
        acc += a[rows, ks] @ b[ks, cols]
    c[rows, cols] = acc
    return c
```

and `matmul.explain(a, b)` would add lines such as:

```text
matrix  dot (128, 256) at line 7: tcgen05.mma.cta_group::1.kind::f16, bfloat16 by bfloat16, 16 of k, into float32
matrix  accumulator of the dot at line 7: tensor memory, 256 of 512 columns, allocated at entry, freed at exit
matrix  stages of the dot at line 7: 4 slots of 48 KiB, 128-byte swizzle, a full and an empty mbarrier each
```

What the compiler needs:

1. **Facts.** A `MatrixUnit.TCGEN05` whose block is (128, N, 16) for `kind::f16`, with the kinds and K per dtype pair,
   the 512 or 576 columns, and `Feature.TENSOR_MEMORY` on sm_110a. `MatrixFacts.of` reads them.
2. **A route.** A `RouteKind.TENSOR_MEMORY` in `route_of`, taken where the target has tensor memory, the operands are
   a kind's types, M is a multiple of 64 (128 per instruction), N a multiple of 16, K of the kind's depth, the
   accumulators fit the columns and the swizzled stages fit shared memory. Anything else falls back to `mma.sync`
   (sm_100a has it) with the reason named, as `route_of` does today. The holder is the block, not a warp: one
   instruction per 128 by N by 16 block, N up to 256, wider tiles as adjacent column ranges.
3. **IL.** A tensor memory pointer type (LLVM address space 6, a 32-bit address) and legal nodes: `NVTmemAlloc`,
   `NVTmemDealloc`, `NVTmemRelinquish`, `NVTcgen05Mma` (d, a descriptor or tensor memory, b descriptor, instruction
   descriptor, an `enable_input_d` predicate), `NVTcgen05Commit`, `NVTcgen05Ld` (shape `32x32b`, count), `NVTcgen05St`,
   `NVTcgen05Wait` and `NVTcgen05Fence`. Their spellings go in `il/print/spellings.py`, as LLVM's
   `llvm.nvvm.tcgen05.*` intrinsics where libNVVM takes them and as inline PTX otherwise, the way `nv.mma_scaled`
   is spelled now.
4. **Allocation pass.** After the matrix pass: sum the columns of the tensor memory tiles live at once, round to a
   power of two in [32, 512], emit the alloc by warp 0 into a shared word at entry, a block sync, the relinquish, and
   the dealloc after a block sync on every exit path. A kernel whose warps can exit early is rewritten to predicate,
   or refused by name, because dealloc is `.sync.aligned`.
5. **Descriptors.** One builder computes the shared memory descriptor from the stage's swizzled layout and the
   instruction descriptor from dtypes, M, N and the transposes. It is shared with the Hopper item `#hopper-wgmma`,
   with the two encodings of section 1. For bf16 by bf16 into f32, 128 by 256, both operands K-major, Table 51 gives
   `0x08400490`; the first example checks it on the device.
6. **The ring.** The `pipelined` ring gets per-slot mbarriers (`#hopper-mbarrier-ring`). Each step's MMA commits to
   the slot's empty barrier; the last commits to an accumulator barrier; the epilogue waits on it, then each warp of
   the warpgroup reads its 32 lanes with `tcgen05.ld`, converts and stores. A zero accumulator folds into
   `enable_input_d = (step != 0)`, as the pass already tracks `_from_zero`.

Warp specialization (`#hopper-warp-specialized`), double-buffered accumulators (2 by 256 columns), the 2-CTA pair
and the block-scaled kinds follow on the same route.

### 4b. Physical: `krn.lang.nv.tcgen05` and a typed tensor memory tile

For users who want control, one namespace object beside `mbarrier` and `bulk`, with four calls, and tensor memory
tiles made by the `zeros` that already takes `space="tensor_memory"`:

```python
from krn.lang.nv import mbarrier, tcgen05


@kernel
def one_product(a, b):
    c = empty((128, 256), dtype=T.f32)
    rows, cols = block.tile(128, 256)
    sa = zeros(T.bf16, 128, 64, space="shared")
    sb = zeros(T.bf16, 64, 256, space="shared")
    acc = zeros(T.f32, 128, 256, space="tensor_memory")  # 256 columns, kernel lifetime
    done = shared_array(T.u64, 1)
    sa[:, :] = a[rows, 0:64]  # plain stores into the shared tiles
    sb[:, :] = b[0:64, cols]
    if thread.index().x == 0:
        mbarrier.init(done[0], 1)
    thread.fence_proxy_async()
    block.sync()
    tcgen05.mma(acc, sa, sb)  # acc += sa @ sb, issued by one thread; a zero acc is not read
    tcgen05.commit(done[0])
    mbarrier.wait_parity(done[0], 0)
    c[rows, cols] = tcgen05.load(acc)  # warp w of the warpgroup reads lanes 32w to 32w + 31
    return c
```

The surface:

- `zeros(dtype, m, n, space="tensor_memory")` is a tile whose lane axis is the first. Its lifetime is the kernel's.
  The compiler allocates, relinquishes and frees it as in 4a, so there is no `alloc`, `dealloc` or permit to forget.
  This is TLX's and Gluon's model, checked earlier than Tilus's and shorter than CuTe's.
- `tcgen05.mma(d, a, b)` is `d += a @ b`. Descriptors, the instruction descriptor and the swizzle of `a` and `b` are
  inferred, and `enable_input_d` comes from whether `d` is known zero. The call is a block collective for control
  flow (checked like `block.sync`) and the compiler elects the issuing thread.
- `tcgen05.commit(bar)` arrives on an mbarrier when the earlier products finish.
- `tcgen05.load(d)` and `tcgen05.store(d, tile)` are warpgroup collectives. A row slice `d[32 * w : 32 * w + 32]`
  inside warp-indexed code is checked at capture against the warp's lane quarter, so the access rule becomes a named
  error, not a silent wrong read.
- `cta_group` is not written. An accumulator of 256 rows under a cluster of two blocks is a pair, `::2`; anything
  else is `::1`. That is a fact of the arguments, which krn infers.
- Off tcgen05 targets every call refuses with the feature, the target and the fix (rule 14).

Raw descriptor integers stay out until a kernel needs them.

### Order of work

1. Land the sm_110a row, then add the tcgen05 facts and `Feature.TENSOR_MEMORY` for it.
2. IL space, legal nodes and spellings; the allocation pass; the descriptor builder.
3. **First milestone.** `krn.lang.nv.tcgen05` and the example above: one block, 128 by 256 by 64 in bf16 with
   integer-valued inputs, so the f32 result is exact and compared to NumPy with equality. Correct on the Thor, and
   the same source emitted with `krn.debug.capture(..., target=Target.of("sm_100a"))` and `krn.debug.emit` compiles
   to an sm_100a cubin. A second example loops over k with `enable_input_d`; a third checks the refusal on sm_120a.
   That meets rule 50.
4. The logical route for `@` with the mbarrier ring, checked against the `test_tensor_core_shapes` products and the
   board's square product.
5. Warp specialization and double-buffered accumulators.
6. Block-scaled kinds through `tcgen05.cp` of scales, which turns the Thor's 4,294 FP4 refusals into products.
7. The 2-CTA pair, then `.ws` and the sparse forms.

## 5. Risks and open questions for the owner

1. **One device.** The Thor is the only tcgen05 card. sm_100a is compile-only for us, with no emulator (rule 27), so
   datacenter correctness rests on the shared instruction forms.
2. **libNVVM.** The November 12 trial accepted tcgen05 on compute_107a. It was not tried on compute_110a. If libNVVM
   refuses an intrinsic, inline PTX is the route, as for the narrow `mma.sync`.
3. **Toolchain on the Thor.** It runs driver 595 (CUDA 13.2) with the lock's 13.5. Cubins work. PTX newer than the
   driver cannot be JIT-compiled there, so krn must ship cubins for sm_110a.
4. **Blocking alloc.** `tcgen05.alloc` waits for free columns. Two co-resident CTAs that need each other (grid sync,
   clusters) and together want over 512 columns would hang. Should krn cap columns per CTA by occupancy, or refuse
   tensor memory under grid sync?
5. **Early exits.** Dealloc needs the whole warp alive. Predicating early returns may cost some kernels. Refuse or
   rewrite?
6. **Naming.** Rule 55 says an asynchronous function starts with `a`. `tcgen05.mma` and `tcgen05.commit` are
   asynchronous, yet `bulk.copy` kept its instruction name. Which applies to `krn.lang.nv`?
7. **The `space=` keyword.** It exposes the space in the physical form. Is `zeros(..., space="tensor_memory")` the
   right constructor, or should tensor memory only ever be inferred?
8. **Raw descriptors.** Should the physical surface also take raw `u64` and `u32` descriptors as an escape hatch?
   I recommend not yet.
9. **Thor's value.** At 273 GB/s most board problems are memory-bound there, so tcgen05 timings on the Thor say
   little about a B300. The Thor proves forms, not speed.

Not verified: the 512-column count on sm_110a at run time (PTX states it for sm_100a and in Table 58); `cta_group::2`
on the Thor in practice; libNVVM on compute_110a; the instruction descriptor value above; TLX's own C++ lowering (I
read upstream Triton's); CuTe's `TmemAllocator` source (I read its use only).

## 6. Experiments on the Thor, December 9

Owner, December 9: "Tmem is used not only on matmul but on attention and other kernels too. We need to think of that.
Experiment it out for real with a few different designs and see what is more suitable and simpler."

The probes are in `tests/hardware/tmem/` and ran on the Thor (sm_110a) in the `bench` environment, Triton 3.9.0; the
job logs are in the lake under `krn/krn.py/evidence/tmem/2026-12-09/`. Every kernel below was checked against torch and
was correct. Times are synchronized wall time; the attention rows are medians of seven interleaved rounds, since the
Thor's clock drifts between runs (torch's own 4096 product ranged from 857 to 1,305 µs across jobs).

**Design A, inferred** (plain Triton: the kernel names only `dot`). The compiler put every accumulator in tensor memory,
emitted one alloc, relinquish and dealloc a kernel, and, unasked, wrote attention's P over S's columns and fed the
second product from tensor memory (`mma` with a tensor-memory A operand). The MXFP8 product placed its scales there
too. **Design B, placed by hand** (Gluon: typed tensor-memory tiles the compiler allocates, every barrier written out).
**Design C, explicit allocate and free** (Tilus, CuTe) was not run: A and B emit the identical allocation sequence, so
writing it by hand cannot be faster, only riskier. CuTe DSL 4.8.1 does list sm_110 if it is wanted.

| Kernel | A, inferred | B, placed | torch |
| --- | --- | --- | --- |
| Attention, head 64, 16 heads × 4,096 | 78.4 TFLOP/s (best of 4 configurations; worst 36.2) | 92.7 (worst 81.5) | 40.9 |
| Attention, head 128 | 67.8 (worst 35.2) | 88.8 (worst 87.1) | 45.4 |
| GEMM fp16 4096, TMA, not persistent | 45 to 48 | 43 | 105 to 160 |
| MXFP8 4096 | 104.5 | not written | 125 (bf16) |

- **Attention.** B is 18 and 31% faster than A's best and never collapses; A halves on two of its four configurations,
  with 255 registers and 84 to 142 spills. Holding O in registers inside B's own kernel is not the cause: that control
  is as fast or faster at head 64 (95.8 against 92.7) and costs 15% only at head 128 with 128-wide blocks (73.5, 38
  spills). A's kernels carry three times the products and two to three times the waits of B's, so its loss is in how
  Triton schedules the loop, not in what lives in tensor memory.
- **GEMM.** A and B are equal. The distance to cuBLAS is persistence and tile order, not tensor memory.
- **Reducing load** (`tcgen05.ld.red`, the row maximum on the read): 0 to 7%, best at head 128 by 128.
- **Plain storage, no product.** A softmax over rows of 512 floats that keeps its 256 KiB block in tensor memory between
  the statistics and the write pass reaches 183 GB/s against 166 when it reads the rows again (torch 167), at 262,144
  rows. Tensor memory is worth having as a place for any tile the register file cannot hold.
- **Code.** A's attention is 17 kernel lines and its GEMM 8; B's are about 50 and 39, plus 8 lines of helpers. Of B's
  attention, about 12 lines concern tensor memory (layouts, two allocations, the P alias, loads and stores) and about 20
  the barriers, their phases and the TMA ring. The burden of the explicit design is synchronization, not placement.
- **Statement order is the register budget.** Splitting B into Gluon aggregates moved the row total's update after the
  second product, which kept the (128, block) weight tile live across O's rescale: at head 128 by 128 that is 128 + 128
  registers a thread, and B fell from 90 to 46 TFLOP/s with 74 spills (head 64 by 128: 10 spills). Summing the weights
  before P is written restored 0 spills and 84 to 95 TFLOP/s (December 9 rechecks, `evidence/tmem/2026-12-09`, in the
  lake). A krn kernel must not depend on where its writer put that line: the compiler should end a tile's live range
  at its last use before a product's wait, which is one more placement rule for the inferred design.

**What this decides.** The simplest design that holds B's speed is inference with placement rules plus a place a writer
can name, with synchronization always the compiler's:

1. `acc += a @ b` keeps its accumulator in tensor memory on targets that have it; the compiler allocates once a kernel
   (as A and B both do), aliases a product's result into the next product's operand when an elementwise map sits
   between them (P over S), and issues one commit and one wait a product, as B does. This is design A with B's
   schedule, and B's kernel holds no information that A's source lacks beyond block sizes.
2. A tile placed by name, `zeros(..., space="tensor_memory")`, for the uses no product implies: staging a block the
   registers cannot hold (the softmax above), a large accumulator kept there on purpose. No allocation, freeing,
   barrier or phase is ever written; question 7 above is answered yes, and tensor memory is not inferred only.
3. Reductions over a tile read from tensor memory become `ld.red` by a rewrite, with no surface of their own.
4. Warp specialization, the cross-warp-group channel the expert Gluon kernel builds in S's spare columns (row maxima and
   totals passed from the softmax warps to the correction warps), and persistence are the `pipelined` and
   `#hopper-mbarrier-ring` work, measured separately; none was needed for B's lead here.

Not measured: design C, warp-specialized hand placement (running Triton's own expert examples on the Thor was refused
by the session's safety classifier, since it meant downloading and executing code there), and any card but the Thor.
