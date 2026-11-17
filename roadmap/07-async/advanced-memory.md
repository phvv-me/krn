## [ ] krn.memory {#advanced-memory}

### [ ] Pipelines {#memory-pipeline}
Depends: #ir-async-effects #group-uniform #memory-shared-life
Refs: 22, 26, 32, 360, 361, 75

Specify a bounded producer/consumer pipeline whose stage moves from free to loading to ready to computing and becomes reusable only after its final consumer completes.

- Host asyncio controls launch orchestration; device pipeline tokens control in-kernel operations and are compile-time awaitable intrinsics rather than host asyncio Futures.
- Keep storage ownership, visibility and operation completion separate.

### [ ] Transfer cases {#memory-cases}
Refs: 22, 26, 32, 9

Misalignment, tails, overlap, negative/zero strides where supported, alias hazards and completion visibility; refuse unsupported settings explicitly.

### [ ] Copies and pipelines {#memory-async}
Refs: 74, 73, 75, 65

Express producer/consumer dependencies in krn. Select synchronous copies, hardware async copies or TMA by capability.

Device byte copies (`Device.copy_bytes`) are a required method of every device. CUDA has them; the Apple GPU refuses by name until the Metal blit path is built, so its device-to-device copy goes through a host array (`copy_out` and `from_numpy`). Acceptance: `copy_bytes` between two Apple tensors moves the first `nbytes` bytes at `destination_offset` and matches a NumPy slice assignment.

#### [ ] Check stage safety {#memory-stage}
Depends: #memory-pipeline
Refs: 74, 73, 75, 65, 360, 361, 363

Validate each stage generation for lifetime, alignment, extent, aliasing, participant scope and waits before reads or reuse.

- Reject reading before copy completion, overwriting while an async matrix operation still reads, and consuming a stale token after wraparound.
- All aliases retain the same stage ownership; changing a view cannot evade the check.

#### [ ] Handle TMA constraints {#memory-tma}
Depends: #memory-stage
Refs: 74, 73, 75, 65, 360, 363

Backend owns tensor-map descriptors, swizzle, barrier arrivals/byte counts and proxy fences. TMA requirements are stricter than generic async copies.

#### [ ] Exercise tails {#memory-pipeline-cases}
Depends: #memory-stage #pipeline-copy-groups
Refs: 74, 73, 75, 65, 9, 360, 365

Exercise pipeline prologue, steady state and epilogue with zero tiles, fewer tiles than stages, exact stage boundaries and ragged tails.

- Initialize masked tile elements to the operation’s required neutral value rather than exposing old ring-buffer contents.
- Check stage wraparound, divergent participation and early failures with independent value oracles and available race/synchronization tools.
- Include two-buffer and three-buffer schedules and a serialized reference; more stages must not imply better performance.

This first acceptance slice covers copies with synchronous consumers; asynchronous matrix consumption is verified separately by pipeline-progressive-cases.

Removed from `src/krn/frontend` on 2026-11-12, because their bodies were placeholders and no capture route lowered them: `Ring`, `ring()` and `Ring.get`/`Ring.put` (#memory-pipeline), `Pending` and its `__await__` (#memory-async), `local_array` and `constant` (below), and `block.roles` with its `Roles` class (below). `copy()` keeps its name: a kernel that calls it is refused at capture by name, and on the host it refuses too.

### [ ] Local and constant arrays {#memory-local-constant}
Depends: #memory-pipeline
Refs: 74

Per-thread arrays (`local_array(dtype, size)`, the `Space.LOCAL` of the memory model) and constant memory filled from a host array while the kernel is captured (`constant(values)`). Missing: a capture handler for each name, since neither is in `compiler/capture.py`, and the placement rule that decides when a local array spills to global memory. Acceptance: on every device, a kernel that gives each thread a 4-element local array and reads a constant table of 8 values produces the NumPy result exactly, and a size that exceeds the target's per-thread budget is refused by name.

### [ ] Warp roles {#memory-roles}
Depends: #memory-pipeline #memory-async
Refs: 74

Split the warps of a block into producer and consumer roles, written as `async with block.roles() as roles: roles.spawn(...)`, joined on exit. Missing: the `block.roles` route, the `Roles` task group, and the lowering that runs the roles on separate warps where the target has them and one after the other where it does not. Acceptance: a producer that streams the tiles of a ring and a consumer that sums them match the serial loop on every device; a target that cannot run the roles concurrently still gives the serial result.
