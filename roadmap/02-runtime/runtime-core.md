## [~] krn.runtime {#runtime-core}

### [~] Close compiler/runtime reports {#runtime-audit}

Reproduce CPU tile-barrier staleness, struct/import duplication, cooperative launch admission and cache/graph eviction issues. Fix or explain refusal; do not mark a report resolved without a case.

State, 2026-11-13: children: barrier accepted, struct import built, cooperative admission and eviction active.

#### [x] Barrier metadata {#runtime-barrier}
Refs: 7, 8

Audit captured barrier effects and reject unsupported divergent participation.

Triage, 2026-11-12: built, its proof to redo. examples/working/925 asserts a CaptureError naming block.sync and the runtime if before any launch, asserts the fixed kernel's output, and exits 0 on crimson, pedro-cvlab and silo in the receipts. The CPU tile-barrier part sits outside this item. Next proof: Keep example 925 on each device as the proof.

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; all 105 examples exit 0 on apple_m4 and neon). Examples: 925_debugging_detect_a_barrier_deadlock.py:54-55 (divergent block.sync refused before launch; CaptureError text asserted to contain "block.sync" and "runtime `if`"), :60 (the fixed kernel's output asserted); 450_threads_sync_a_simd_group_tile.py:66-69 (8-lane tile on apple_m4 refused, TargetError feature "warp.sync", reason "every lane of the SIMD group" asserted) and :60 (rotated tile asserted equal to expected); 420_threads_reduce_a_block_through_shared_memory.py:37-45 (block.sync between rounds, asserted at 74). Not shown by an example: The CPU tile-barrier part, which the item excludes, is not checked here. Matches the Triage proof (keep 925 on each device).

#### [~] Struct capture {#runtime-struct-import}
Refs: 7, 8

Repair struct/helper import capture using precise typed identities and source spans.

State, 2026-11-13: `tests/integration/test_struct_helper_imports.py` passes on the Mac.

#### [~] Cooperative admission {#runtime-cooperative-admission}
Refs: 7, 8

Reject cooperative launches whose occupancy or target capability requirements cannot be satisfied.

#### [~] Cache eviction {#runtime-eviction}
Refs: 7, 8

Make cache eviction respect in-flight compilation and execution ownership.

Triage, 2026-11-12: built, its proof to redo. budget.py caps maps at SPECIALIZATIONS = 128 (line 22) and _BUILDS drops the oldest artifact (backends/_cuda_python.py 563-564). Loaded kernels live per context in _programs (cuda_backend.py 465-503), so evicting compile artifacts cannot unload a kernel in flight. The concurrent-launch case is unpr…. Next proof: Integration case: more specializations than the cap while launches are in flight on a card, checked against NumPy; plus a run with cache.dir set.

### [~] Retain launch arguments {#async-lifetime}
Refs: 11

Keep buffers, library handles and graph resources alive through actual completion, including cancellation and drain timeout.

Where a call keeps what it enqueued (manager, 2026-11-06, for #async-lifetime and #specialization-budget): `keep(*held)` is part of the abstract `runtime.api.Stream`, and the emulator and CUDA streams implement it. Each one holds its references until the work enqueued before the call completes: CPU at the next synchronize, Metal in the command buffer's completion handler, and CUDA through the existing `CUDAStream.keep`. Every library call (the cuBLASLt `run`, cuSPARSE plans, the cuBLAS multiply) calls `stream.keep(...)` with its operands and its workspace right after enqueueing, and takes the abstract `Stream`, never a protocol of its own; `lib_nvidia`'s stream Protocol goes. A captured graph keeps everything its nodes kept, for the graph's lifetime. A per-stream workspace cache (`Session.scratch`, `Plan.spare`) may be re-keyed or evicted freely, because evicting drops only the cache's reference and a kept workspace lives until its last kept work completes. Test it device-free with a fake stream that records `keep` and completes on command.

Triage, 2026-11-12: built, its proof to redo. Keep sites exist: cuda_backend keep_launch (line 162), cuSPARSE stream.keep (lib_cusparse.py 370), cuBLASLt stream.keep (lib_cublaslt.py ~541), the Metal keeper (metal_backend.py 323-329), and drain with a timeout (asyncio/drain.py). The cancel-while-in-flight case is unproven. Next proof: On a real card: launch a kernel on temporaries, drop them, cancel the awaiting task, collect, sync, compare; repeat under a drain timeout.

#### [x] Callback cases {#async-callbacks}
Refs: 11

One callback failure cannot strand later subscribers; late subscription must observe a completed event.

#### [x] Cancellation cases {#async-cancel}
Refs: 11

Cancel before launch, during execution and during drain; verify backpressure release and eventual cleanup.

#### [~] Thread and stream cases {#async-threads}
Refs: 11

Verify per-context/per-thread/per-stream ownership, cross-thread notification and free-threaded behavior.

State, 2026-11-13: `test_threads.py`, `test_thread_streams.py`, `test_threaded_first_use.py` and `test_graph_capture_threads.py` exist and the free-threaded environment `krn-ft` runs. Open: simultaneous compile, configure, cache, callback and teardown cases; two tests wait in `runtime/completion.py` `_queue.get()`.

### [~] Runtime and tooling {#done-runtime}
Refs: 7, 8

Historical implementation inventory; requalify the named paths at the current revision before claiming support. Frozen values, device facts/detection, native loader, official CUDA bindings, nvmath integration, host errors/logging, awaitable events, graph/launch paths and CPU/CUDA caches.

### [~] Free threading {#runtime-threads}
Depends: #num-config-snapshot
Refs: 101, 102

Support Python 3.14 and 3.14t first, testing GIL state after enabled bindings load and simultaneous compilation, configuration, cache access, launches, callbacks and teardown.

### [x] Python support {#runtime-minors}
Refs: 7, 8

Admit each newer released Python minor only after its installation and compatibility lanes pass; keep the current Python restriction until those results exist.

### [x] Lazy imports {#runtime-lazy}
Refs: 7, 8

Import optional backends only on demand without hiding missing dependencies or turning a successful CPU import into a GPU support claim.

### [~] Import evidence {#mod-import-evidence .verify}
Depends: #runtime-lazy
Refs: 179

Measure a fresh-process public import and verify that unrequested native backends and GPU contexts remain uninitialized using loader and context observations.

Triage, 2026-11-12: built, its proof to redo. Re-run today in a fresh Mac process with no GPU work: no native backend module is loaded after import krn. Not committed as a subprocess test, and no device-opened observation was made. Next proof: Integration subprocess test: import krn in a fresh interpreter, assert the loaded native set, and assert that no device was opened.

### [-] Installation footprint {#mod-install-footprint .verify}
Refs: 179, 180

Measure download bytes and installed dependency bytes for each isolated package set without counting the development environment as the runtime.

Triage, 2026-11-12: retired. merged into mod-footprint-cpu, mod-footprint-cuda and mod-footprint-metal.

#### [ ] CPU package {#mod-footprint-cpu .verify}
Depends: #release-cpu
Refs: 179, 180

Record the base CPU package closure with Python and platform identity while listing llvmlite separately.

#### [ ] CUDA package {#mod-footprint-cuda .verify}
Depends: #release-gpu
Refs: 179, 180

Measure the CUDA extra separately from optional vendor math and reference packages while identifying cuda.bindings, cuda.core, libNVVM and host driver requirements.

#### [ ] Metal package {#mod-footprint-metal .verify}

DEFERRED (owner, 2026-11-06): returns with the Apple GPU backend (Mojo)
Depends: #release-gpu
Refs: 179, 180

Measure the Metal extra and document which SDK and operating-system frameworks remain outside the installed package closure.

### [~] Compilation cache identity {#runtime-cache-identity}
Refs: 9

Include compiler identity, effective CPU ISA, argument signature, source, flags and numerical policy in reusable compilation-artifact keys and reject incompatible cached artifacts.

### [~] Async cancellation {#error-group-async}
Depends: #async-callbacks #async-cancel #async-threads #error-group-shape #error-group-progress
Refs: 351, 354

Preserve Python TaskGroup cancellation and exception nesting on the host while retaining submitted work and its buffers until actual device completion.

- Canceling an awaiting coroutine is not a device preemption API; prevent new submissions and drain already submitted uses.
- CancelledError-only exits are not ordinary kernel failures, and KeyboardInterrupt/SystemExit retain Python control-flow treatment.

State, 2026-11-13: example 811 catches device failures in an asyncio `TaskGroup` on both Mac devices. Open: cancellation while work is submitted, and the CUDA rows.
