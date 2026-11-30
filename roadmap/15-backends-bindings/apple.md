## [~] Apple: GPU, CPU and NPU {#apple}

Owner decisions of 2026-11-08 (CONTRIBUTING rules 20 to 24): every Apple device a route reaches, with each backend's differences in results and speed documented.

### [x] Apple GPU through AIR {#backend-adapter-metal}
The LLVM IR printer's AIR dialect, Xcode's metal-as and metallib, PyObjC Metal. Lanes A1 to A3, D1, E2. Evidence: 49 working examples exit 0 on the M4 Pro; `krn-hardware` 124 passed. Precise `air.*` math, 2 to 4 ULP.

### [~] Metal argument buffers {#metal-argument-buffers}
Lane E3, 2026-11-09:
- Past 31 parameters, the first 30 stay arguments, and slot 30 holds a u64 table: buffer `gpuAddress` values and zero-extended scalars, loaded in the entry block.
- `useResources` keeps the reached buffers resident, and the graph path does too.
- Kernels with 31 parameters or fewer print byte-identical AIR.
- Example 650 and the string kernels run on the M4 Pro (tests/integration/test_buffer_parameters.py).
- Open: the launch-overhead measurement against one path for every kernel, and graph replay of a table kernel.
**Do.** Pass a kernel's buffers through one argument buffer (each buffer's `gpuAddress` written into a constant buffer, residency through `useResource` or a residency set), so a kernel is no longer capped at 31. There is no configure switch and no warning, since correct behavior is never opt-in. Measure the launch overhead with and without it, and take one path for every kernel if the difference is within noise. **Check.** Example 650 and the string kernels (case mapping, strip, concatenation) run on the M4 Pro.

### [~] Device print and logging on Metal {#metal-print}
Print was built by lane P1 (2026-11-09) and verified by the manager. Each print lowers to `@air.os_log` from krn's own AIR, with no Metal frontend flag needed. A double argument's bits are built with integer operations, since Apple has no fp64 and the Metal compiler crashes on a computed fpext to double. Each printing launch gets one MTLLogState of 1 MiB, and a krn line counter reports lost lines as a warning. Lines reach fd 1 when the launch settles. Notebook 900 runs on the M4 Pro, and `tests/integration/test_device_print.py` passes, with 2,000 lanes matching NVIDIA's format as a multiset. The NVVM text is byte-identical. AIR level mapping: 0 default, 1 info, 2 debug, 16 error, 17 fault.

### [ ] krn.log inside kernels, on every backend {#kernel-log}
Manager's ruling, 2026-11-09, from the existing design. `krn.configure(log.transport=...)` already names the ring as the transport that "works on every backend", so `krn.log` in a kernel lowers to the ring (`src/krn/log/ring.py`, with its drop-counting head) on NVIDIA and Apple alike. It never uses os_log or printf, so its behavior is identical across backends. Levels map to Python logging, and records drain to the host logger named in the call. **Check.** One example logs from many lanes on NVIDIA and Apple, with the same records and the same loss accounting.
Owner, 2026-11-08: exactly the same behavior as on NVIDIA. **Do.** A device `print` and `krn.log` whose output reaches the host in the same order and format as CUDA's printf (route chosen by lane R2: Metal shader logging or a host-read buffer). **Check.** Notebook 900 runs on the M4 Pro, and its output matches the NVIDIA run's output line for line.

### [~] Graph replay on Metal {#metal-graphs}
Phase 1 built by lane G1 (2026-11-08) and verified by the manager. It replays through indirect command buffers (`src/krn/runtime/metal_graph.py`), and example 805 runs unchanged on the M4 Pro. `tests/integration/test_graphs.py` adds a multi-MB residency row, which also passes under `MTL_DEBUG_LAYER=1`. Replay is 2.4x faster to enqueue for 32 launches. ICB execute costs about 45 µs per command, which phase 2 explains and measures. Phase 2: residency sets, the per-command cost, an Apple row in the hardware harness, and the CUDA sync and copy refusals checked on silo. Phase 3: rebinding, after argument buffers.
Owner, 2026-11-08: build it, after a research lane (R1) surveys what others do (tinygrad, MLX, PyTorch MPS, llama.cpp). **Do.** Record and replay a launch sequence, likely with indirect command buffers. **Check.** Example 805 runs on the M4 Pro, and the replay's launch overhead is measured against plain launches.

### [~] Sanitizer and CUPTI equivalents on Metal {#metal-sanitizer}
Lane E3, 2026-11-09:
- `krn.debug.ShaderValidation` reruns a script in a child process with MTL_DEBUG_LAYER, MTL_SHADER_VALIDATION and MTL_SHADER_VALIDATION_REPORT_TO_STDERR set. It parses "Invalid Metal usage: Invalid load|store ..." into the same `SanitizerReport` as `ComputeSanitizer`.
- Metal gives no thread, block, access size or source line.
- Example 920 runs on Apple.
- Open: GPU counters and the CUPTI side.
Owner, 2026-11-08. **Do.** Get as close as possible to compute-sanitizer and CUPTI, starting with Apple's shader validation layer (out-of-bounds and null access), then GPU counters and timestamps, plus what krn can compile in itself (bounds checks, race instrumentation). Research lane R2 writes the gap matrix and the staged plan. **Check.** Example 920 runs on Apple and reports an injected out-of-bounds write with its kernel and line.

### [x] Decided: no f64 on the Apple GPU {#apple-f64 .decision}
Owner, 2026-11-08: f64 on the Apple GPU is refused with krn's explained error, not emulated. Apple GPUs have no 64-bit float hardware. Accelerate's double-precision vectors run on the CPU, where f64 is native, so they serve #apple-cpu. Examples 140 and 210 keep their refusal on Apple.

### [~] Apple CPU backend {#apple-cpu}
**Do.** An llvmlite in-process JIT of the same LLVM IR with a host triple, Accelerate for libraries. Reduction reordering only through a `krn.configure` mode. **Check.** The working examples run on the M4 Pro CPU against NumPy.

### [~] Apple's devices as general tools {#apple-general-tools}
Owner, 2026-11-30: "yes, we need to make them bodies of general and built them flexibly into the framework so end users
can use the neural engine and mps tools easily. We should make a general graph tool and maybe a system to call tensor
cores, neural engine and such generally"; "ok to call the private apis, lets just create a simple and clear interface for
it". Built the same day on the M4 Pro; what a user writes, what each device runs, and what is refused by name:

**One private module, one public surface.** Every call of the Neural Engine's private classes (`_ANEInMemoryModel`,
`_ANERequest`, `_ANEIOSurfaceObject`) and of IOSurface is in `krn._internals.apple.ane` and typed by
`src/stubs/objc.pyi`; no other module reaches them. `krn.lang.apple.npu` is the public surface: `unavailable()` says why
the engine cannot run on a machine, `program(key, mil)` compiles and loads a MIL program once for a key, `LOADED` is the
cap (100 of the daemon's 128, the oldest unloaded past it), `Program.evaluate(inputs, outputs)` runs it on krn tensors in
place and returns when it has finished, `unload_all()` gives the programs back, and `matmul` is the float16 product with
the GPU's share (`rows_of`). Whatever the engine does not take raises `Declined` with the reason.

**Plain functions of tensors.** `krn.lang.apple.mps.matmul` (float16, float32, or float16 into float32, a transposed view
read by a flag, `first=` for the rows another device leaves), `mpsgraph.matmul` (float32, float16, bfloat16),
`mpsgraph.convolve`, `reduce` and `scan`, and `npu.matmul` each multiply or run in place in the tensors' buffers on the
current stream with no copy, raise `Declined` naming the reason for what they do not take, and have a `prepare` that
builds once what a call builds every time (the MPS kernel and matrices, the compiled graph and its tensor data, the
engine's program and surfaces) and returns what runs it.

**The host `@` is one `General`.** `krn.lib.lib.multiplied` has krn's own kernel and the library's dispatcher as its
portable body and, on an Apple GPU, the bodies `npu`, `mps` and `mpsgraph` (`@multiplied.on(Apple, label=...)`), none a
`Candidate` any more. The first call of a problem class times each body that takes it, in steady state and with the
first calls of a library left out (MPSGraph takes about 40 to settle), keeps the fastest (the first within 5% of it in
the order the bodies were written), and later calls of the class run it. `Lib(mode=...)` or `Lib(matmul=...)` pins a call
to a body by label (`"vendor"` to the device's, `"ours"` to the portable one), a call under graph capture runs the
portable body, and `explain_matmul(...).algorithm` names the body. A pin that the body cannot honor is refused by name,
as a pin of a library the device lacks is.

**A plan is a call made once.** `lib.plan_matmul(a, b)` returns a `MatmulPlan`: the fastest body is chosen by timing each
body's prepared run, what the body builds every call is built once, and `plan()` queues the product and returns `out`.
Making the plan runs the product once. `General.plan` is general: any host function with `prepare` functions on its
bodies has plans. MPS now encodes into the device's open command buffer with the kernels around it (one commit for 64,
where a vendor kernel took a command buffer and a commit of its own), and the empty bias of our product is made once for
each device, in a tensor of 4,096 elements, since a launch passing a one element tensor cost 15 microseconds more.

**The graph tool.** `krn.lib.graph.Graph` records the products, element-wise operations (`+ - * neg`, relu, gelu, silu,
sigmoid, tanh, exp), a row bias, a softmax, the sum, mean and max of an axis, and a transpose of the values a user
writes with, nothing running, the shape and type of each operation known as it is made; `compile()` freezes it and
`compiled(*tensors)` returns a tuple of outputs, or `compiled.plan(*tensors)` a plan that runs it again. It is one
`General` (`executed`): the portable body replays the operations as krn's own tensor operations and `lib.matmul`, on
every device; on an Apple GPU `mpsgraph` lowers the whole graph to one compiled MPSGraph executable, and `npu` lowers it
to one Neural Engine program where every operation (the product, `+ - *`, the bias, relu, sigmoid, tanh, exp, gelu, silu,
softmax and the transpose, each probed against NumPy), every type (float16) and every shape (whole rows of 32 up to
16,384) is one the engine takes and every input and output stands on a page. A body that does not take the graph says
why, and the pin of one a device has no graph for is refused by name. On the M4 Pro at 2048 cubed `gelu(x @ w + r)` runs
in 2.05 ms on the engine, 5.40 on MPSGraph and 5.96 as krn's operations, and `softmax(q @ k^T)` in 2.51, 6.13 and 4.49
(`#apple-graph-measured`). Not built: a convolution (it lowers to `mpsgraph.convolve`, which exists, and to the engine's
`conv`, which needs the weights as a program constant), a reduction on the engine (its result is a vector too small to
stand on a page), a batched product, weights as constants, a graph with several element types, and a lowering of the
graph on a card (cuDNN's graph API, or a CUDA graph of krn's operations).

**A matrix engine asked for by name.** `krn.lib.engines.engines(device)` lists the units the target's facts say it has:
the tensor cores of an NVIDIA GPU (`Target.tensor_core`, `matrix_instruction`), the simdgroup matrix of an Apple GPU and
the Neural Engine where the library has it, each with the pairs of types it takes. `engines.matmul(a, b,
engine="neural engine")` multiplies on the one named, `engines.explain(a, b, engine=...)` says what forms the product (the
PTX `mma.sync` of the pair, the unit's 8x8x8 block, the MIL program), and a name the device lacks or types the unit does
not multiply are refused with the names the device has. The M5's tensor units and a card's block-scaled forms join the
list when their facts are in the target. The units a kernel's own `@` of tiles forms products on are the same ones, so
this is the host call of what the matrix pass already does.

**Open.** The engine as a body of `conv` (weights as constants, 14 TFLOP/s at 2048 cubed in the study), the graph's
lowering on a card, a reduction on the engine, the engine's energy beside the GPU's (not measured), and a convolution in
the graph tool.

### [~] NPU surface {#apple-npu}
Built 2026-11-30 (`krn.lang.apple.npu`, [study](apple-study.md#apple-npu-built)): float16 products compiled to MIL
(`matmul` of two run-time inputs), loaded through the private in-memory compiler, at most 100 programs at once (the
oldest is unloaded past that; the process holds about 128), and evaluated on IOSurfaces that wrap the pages of Metal
buffers, so the engine reads and writes a krn tensor in place. Open: shared events, precisions beyond fp16, the
convolution that bakes a constant weight into the program (14.0 TFLOP/s at 2048³ against 9.9 for run-time operands,
unbuilt since a product of two tensors has no constant), and the energy of a product. **Do.** The remaining pieces.
**Check.** The split matmul as an example, with energy measured against the GPU alone.

### [~] Shared allocation across Apple devices {#apple-shared-alloc}
Depends: #allocator-contract
Found 2026-11-30: an IOSurface created with the `IOSurfaceAddress` property wraps the pages of a Metal buffer, so a krn
tensor is readable by the NPU in place with no allocation API at all (`npu.surface_of`, one surface for a buffer's
life); the Metal buffers `newBufferWithLength` makes start on a page. A matrix that is a view, strided, transposed or
in a buffer off a page is refused by name and the next route takes it. **Do.** `krn.memory.shared(shape, dtype,
devices=(...))` still waits for #allocator-contract: it would allocate one IOSurface-backed buffer and alias it on each
named device, which the wrapping already does for an existing one. It replaces the deferred memory-unified decision
(D5). **Check.** An example writes on the CPU, reads on the GPU and the NPU, and agrees with NumPy with zero copies (the
host and device addresses match).

### [x] NPU library route for matmul {#apple-npu-route}
Depends: #apple-npu #apple-shared-alloc
Done 2026-11-30: `npu.Npu` is a candidate of `lib.matmul` (the host `@`), admitted for float16 operands and a float16
result whose extents are multiples of 32 up to 16,384, and only where the model of `rows_of` says it beats the GPU by
8% (from 1024³, which measured 347 microseconds against 368, 1.06 times; 2048³ 2.2 times, 4096³ 2.2 times). It is the
first of the static order of an Apple target (`npu`, `mps`, `mpsgraph`, `ours`) and `lib.explain_matmul` names it; the eighth call's
contest of the library still runs where the product takes under 5 ms. A wider type is refused by name (`float16`), a
program the daemon refuses declines to the next route, and a graph capture never takes it. The study's convolution form
with a constant weight is not built. Measured table: [product-schedules](../05-profiling/product-schedules.md#apple-matmul-table).
**Do.** Nothing open on the route. **Check.** `tests/integration/test_matmul_float16_routes.py` runs sizes that take
MPS, the engine alone and a split, and the pinned route, against NumPy within the float16 bound.

### [x] Split dispatch across devices {#apple-split}
Depends: #apple-npu-route
Done 2026-11-30 inside the route, not as a public `krn.split`: the engine takes the first `rows_of(m, n, k)` rows of
the output and MPS the rest, MPS's command buffer committed first and the engine's evaluation, which blocks the host,
running while it works (the ten shapes of the [study](apple-study.md#apple-npu-built) at 1.3 to 2.25 times MPS). The
fraction is measured per shape and carried by a model of the two devices. **Do.** A public `krn.split(op, out,
{gpu: 0.25, npu: 0.75})` waits for a second consumer of the idea; the events of the NPU side are not built, the host
blocks. **Check.** The 2048³ product splits 0.61 and runs 13.1 TFLOP/s (1,315 microseconds, `final-f16.jsonl`; the study measured 13.6 at 0.625 and 17.8 with a
constant weight), and agrees with NumPy.

### [~] A product's ring filled by plain loads {#apple-register-ring}
Built and measured 2026-11-30 ([study](apple-study.md#apple-ring-measured)): correct, and 15 to 45% slower than the
plain loop at every schedule of the sweep on the M4 Pro (float16 1024³: 548 against 448 microseconds at 64 by 64 tiles
and a K step of 32; 4096³: 34,113 against 26,259). A loop that leaves `stages` out therefore stays the plain loop on
Apple, and a written `stages=2` runs the ring (a larger count is refused by name). The cause of the slowness is not
found: the stage rows' bank conflicts, the optimizer, the load alignment, the memory traffic and the schedule were each
ruled out by a measurement, and the plain loop itself is 15% under MPS and MLX. **Do.** Find what bounds the plain
loop with the GPU's instruction trace; the ring is worth another measurement on an M5, whose scheduler may differ.
**Check.** The product sweep of `05-profiling/product-schedules.md` on the M4 Pro, ring against plain: done.

### [ ] Probe the hidden asynchronous copy {#apple-async-probe}
**Do.** One kernel that calls `air.simdgroup_async_copy_2d` from krn's printed AIR, compiled on the M4 Pro under macOS 26,
recording whether the backend accepts it and what it costs. The Metal 4 frontend refuses the intrinsic and the m5-gemm
port reports backend crashes on IR workarounds; an unread copy hung M1 GPUs. No route is built on it whatever the result.

### [ ] Metal 4 tensors on the M5 {#apple-m5-tensor}
Waits on an M5 in the fleet and on the owner's word about a one-line wrapper of `mpp::tensor_ops::matmul2d`, read back
for the AIR it lowers to, as `header_link.py` does for NVIDIA's headers ([study](apple-study.md#apple-study-m5)).

### [ ] Xcode-free route {#apple-no-xcode}
Deferred (rule 23): an LLVM bitcode downgrader plus our own metallib writer, only if the Xcode toolchain causes problems.

### [x] Fences on the Apple GPU {#apple-fences}
`thread.fence_*` failed at pipeline creation on the M4 Pro (`XPC_ERROR_CONNECTION_INTERRUPTED`): the shared printer emitted LLVM `fence`, which the GPU compiler rejects for every order and scope. The dialect now has a `fence` method; Apple prints `air.atomic.fence(i32 flags, i32 order, i32 scope)` with flags 3 (device and threadgroup memory), order 4 (acq_rel) or 5 (seq_cst), scope 1 (threadgroup) or 2 (device; Metal has no system scope). Order values from the `__METAL_MEMORY_ORDER_*` macros: relaxed 0, acquire 2, release 3, acq_rel 4, seq_cst 5 (1 acts as relaxed). Litmus tests (2 to 4 million trials per cell) show no difference between orders; they only separate plain accesses from atomic or fenced ones, so krn claims no ordering beyond 'accepted and passed through'. Done 2026-11-11 with real-device tests.
### [ ] Block barrier scope {#apple-barrier-scope}
`block.sync()` prints the two-argument `air.wg.barrier(3, 2)`, which times as device scope (AIR_BARRIER_SCOPE = 2 is device in the `thread_scope` enum; the old comment said threadgroup). Metal's own `threadgroup_barrier` is the three-argument `air.wg.barrier(flags, order, scope)` with default (flags, 5, 1). Measured on the M4 Pro (1024x256 threads, 4000 barriers per thread, median of 25): (3, 2) 3.698 ms; (3, 4, 1) and (3, 5, 1) 2.98 ms, 0.805x; (3, 5, 2) 3.698 ms. All forms were correct on a neighbor exchange; order 0 or 1 was wrong in 256 of 256 repeats. **Do.** Print `(3, 5, 1)`; it matches `__syncthreads` (a block-level barrier over shared and global memory). **Check.** krn-hardware, examples 410 to 445 and 925 stay green; the AIR text of kernels with a barrier changes and nothing else; a barrier-heavy example gets faster.

### [~] A barrier loop with a partial last round reads stale shared memory on apple_m4 {#apple-partial-round-stale}
Found 2026-11-13 by bug lane b2 (a correctness defect; `neon` is right). A kernel that stages a tile through shared memory in a loop with a block barrier per round gives wrong results when the last round is partial: with 32 threads and n = 37 or 70 elements, and with 64 threads at n = 100 only; full rounds are correct. The suspected pass is the AIR lowering of the shared-memory staging store and its barrier ordering for the masked tail round (notes and boundaries in the lane's `o3.md`, minimal reproduction `stage_probe3.py`, both under `/tmp/krn/m2/bug/b2/`; copy them into the item when it starts). **Do.** Find the root cause in the AIR lowering and fix it there, never in an example. **Check.** A working example runs the staged loop with n in {1, 31, 32, 33, 37, 64, 70, 100} and thread counts 32 and 64 on `apple_m4` and `neon` and agrees with NumPy; the IR of ten unrelated examples is unchanged.
