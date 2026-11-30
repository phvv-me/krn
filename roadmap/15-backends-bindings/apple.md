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

### [ ] NPU surface {#apple-npu}
**Do.** An open, experimental surface in `krn.lang.apple.npu`: MIL programs through the private in-memory compiler, IOSurface buffers shared with the GPU, shared events, and precisions beyond fp16 where they exist. Known limits: fp16 only today, at most 127 programs per process. **Check.** The GPU and NPU split matmul (17.8 TFLOP/s at 2048³) as an example, with energy measured.

### [ ] Shared allocation across Apple devices {#apple-shared-alloc}
Depends: #allocator-contract
**Do.** `krn.memory.shared(shape, dtype, devices=(...))` allocates one IOSurface-backed buffer and aliases it on each named device with no copy: the GPU through a no-copy Metal buffer over the surface, the CPU through its base address, the NPU through the surface itself. It replaces the deferred memory-unified decision (D5). A device that cannot alias it raises `NotImplementedError` naming the device. **Check.** An example writes on the CPU, reads on the GPU and the NPU, and agrees with NumPy with zero copies (the host and device addresses match).

### [ ] NPU library route for matmul {#apple-npu-route}
Depends: #apple-npu #apple-shared-alloc
Measured on the M4 Pro (2026-11-30, [study](apple-study.md#apple-study-npu)): a float16 product with a constant
operand runs 1.70, 10.11, 14.03 and 8.26 TFLOP/s on the NPU at 512³, 1024³, 2048³ and 4096³, against 0.67, 4.11, 5.62
and 6.02 for MPS on the GPU. It is a route of the host `@`, admitted only for float16 operands and result.
**Do.** `krn.lang.apple.npu` compiles matmul and 1x1 convolution to MIL (fp16, channels-first), caches the compiled program by shape, and counts loaded programs against the 127 limit. Admitted only where it measures better than the GPU in time or energy (owner, 2026-11-08). **Check.** Matmul on the NPU agrees with an fp32 NumPy reference within the fp16 bound, and the refusal for an unsupported operation names the feature and the NPU.

### [ ] Split dispatch across devices {#apple-split}
Depends: #apple-npu-route
**Do.** `krn.split(op, out, {gpu: 0.25, npu: 0.75})` partitions the output rows by the given fraction and launches each part on its device, ordered with events (shared events on the NPU side), returning one completion. The fraction is given or measured, never hidden. **Check.** The split matmul example reproduces the 17.8 TFLOP/s result at 2048³ (research/backend-study/ane/) and agrees with NumPy, with energy measured against GPU alone.

### [ ] A product's ring filled by plain loads {#apple-register-ring}
**Do.** On a target with no asynchronous copy, a product's operand stages are two threadgroup slots: each step loads the
next tile into registers, multiplies from the current slot, then stores the registers into the other slot, with one
barrier a step (the double-buffered GEMM of yaroslavvb/m5-gemm, 3.2 times single-buffered at 1024² on an M5 Max and
even at 4096², [study](apple-study.md#apple-study-instead)). **Check.** The product sweep of
`05-profiling/product-schedules.md` on the M4 Pro with and without it; it becomes what a loop that leaves `stages` out
takes on Apple only where it measures faster.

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
