## [~] krn.groups — Cooperative algorithms {#groups}
Gate: Atomic/memory scopes agreed; membership and execution scope remain distinct.

### [~] Define group identity {#group-model}
Refs: 24, 27, 29, 32

Represent membership, rank, size and synchronization scope for lane/subgroup/block; add cluster/grid only with real launch support.

A group's `sync()` is a barrier and a memory fence over that group's lanes, and no wider. So `tile.sync()` on a statically sized partition orders shared-memory accesses among the lanes of one tile, as `llvm.nvvm.bar.warp.sync` does on the cuda-python backend and the SIMD-group barrier does on the Apple GPU backend (Mojo) for a SIMD-group-sized tile. The shared-memory lifetime and race checks treat it as a barrier for an access pair only when both lanes are in the same tile: the reader's index is the writer's tile base plus a rank in the tile (`tile.rank()`, `tile.size()`). A pair that may span tiles still needs `block.sync()`, and is refused with the message that names it. The emulator runs `tile.sync()` as a barrier over the tile's lanes. Decided by the manager on 2026-11-06 (for #runtime-audit's `test_a_tile_sync_publishes_each_lanes_shared_write_to_its_tile`); the owner may reverse it at the milestone review.

#### [~] Width portability {#group-width}
Refs: 24, 27, 29, 32

Query or specialize supported subgroup width. Remove assumptions that every vendor uses 32 lanes; validate full and partial groups.

Triage, 2026-11-12: partly built. Missing: derive lane tree and WARP_LANES from warp size; NVIDIA partial-group cases.

#### [~] Converged participation {#group-uniform}
Refs: 24, 27, 29, 32

All required participants must encounter matching collectives. Reject divergent barriers/partitions; define inactive-lane and invalid shuffle-source behavior.

A collective's required participants are its group, so the conditions on its path must be uniform over that group. For a block collective (`block.sync`, `block.sum`), the uniform values are those of Rule 3 in #error-barriers (`errors.md`). For a warp collective (`warp.*` shuffles, votes and reductions, and helpers built on them such as `lane_sum`), they are the same, plus `warp.index()` and any value computed only from those. So the block-reduction idiom `if warp.index() == 0: total = lane_sum(partials[warp.lane()])` is admitted. The same call under `if warp.lane() < 4` is refused with the existing message that names the collective. `warp.lane()`, thread indices, loads, atomics and `items` variables are never uniform. A local assigned only uniform values (`w = warp.index()`) is uniform.

Where each is checked: a helper or composed collective (`lane_sum`, `warp.sum`) is refused at capture. A direct collective (`block.sync()`, `warp.*`, `grid.*`, `cg.*`) is refused at backend admission (`exits.check_collectives`, the `CheckCollectives` pass), so the emulator still runs the kernel and reports the divergent barrier as its runtime `Deadlock`, which #example-assert-emulator and `05_deadlock` show. Tiled kernels and krn's own library spans are exempt. A composed collective inside a loop is judged with the loop's bounds on its path, like one under an `if`.

Two declared groups are exempt from the uniform rule because the program names their participants. A warp op with an explicit lane mask (`mask=...`) takes its mask as the participant set, as the `.sync` warp intrinsics of the cuda-python backend do; the emulator checks that every masked lane arrives. Ops on a coalesced group (`cg.coalesced_threads()` and groups partitioned from it) take the lanes that reached it together. A statically sized partition of a warp or block follows the uniform rule over its own group. Decided by the manager on 2026-11-06; the owner may reverse it at the milestone review.

Triage, 2026-11-12: partly built. Missing: define invalid shuffle-source behavior; tests for the exemptions, lane_sum idiom and uniform local.

#### [~] Forward progress {#group-progress}
Refs: 24, 27, 29, 32

Do not implement a global barrier using spin loops on independently scheduled blocks. Grid/cluster synchronization needs explicit runtime admission.

Triage, 2026-11-12: built, its proof to redo. Admission built: compiler/admission.py:87 Feature.GRID_SYNC; backends/_cuda_python.py:479 _cooperative_grid; grid.sync's spin barrier (nvvm/synchronization.py ~78-100) runs only under cooperative admission, consistent with the Contract; cluster sync gated by Feature.CLUSTERS; no card proof. Next proof: An example with a grid sync on sm_86, sm_89 and sm_120a (a launch that fits, and a refusal for one that does not); a named refusal on Apple.

### [x] Collective primitives {#group-collectives}
Refs: 24, 27, 29, 30, 32

Implement broadcast, vote, shuffle, reduce, scan and arg reductions with explicit identities, tie rules and exclusive/inclusive semantics.

#### [~] CUDA cases {#group-cuda}
Depends: #group-width #group-uniform #group-progress
Refs: 24, 27, 29, 30, 32

Tiled and coalesced groups, cooperative grid launch, occupancy limits and cluster capability.

Triage, 2026-11-12: built, its proof to redo. Tile (frontend/groups/cg.py:289) and Coalesced (cg.py:393), tiled_partition and coalesced_threads exist; example 430 asserts tiles of eight (lines 52, 57); Cluster (cg.py:510) and sm_90 cluster catalog rows exist; grid and cluster sync and occupancy unproven. Next proof: Examples for grid and cluster sync on silo (sm_120a) and an occupancy refusal on pedro-cvlab or crimson.

#### [-] HIP cases {#group-hip}

DEFERRED (owner, 2026-11-06): returns with the AMD backend (hip-python and FlyDSL)
Depends: #group-width #group-uniform #group-progress
Refs: 24, 27, 29, 30, 32

Wave-size differences, mask width and supported cooperative launches; gate cluster APIs by actual architecture.

Retired, 2026-11-13: AMD is out of scope (owner, 2026-11-13).

#### [~] Intel cases {#group-sycl}

DEFERRED (owner, 2026-11-06): returns with the Intel backend (llvmlite SPIR-V)
Depends: #group-width #group-uniform #group-progress
Refs: 24, 27, 29, 30, 32

Group/subgroup functions, convergence and implementation-selected reduction order.

#### [~] Metal cases {#group-metal}

DEFERRED (owner, 2026-11-06): returns with the Apple GPU backend (Mojo)
Depends: #group-width #group-uniform #group-progress
Refs: 24, 27, 29, 30, 32

SIMD-group and threadgroup barriers of the Apple GPU backend (Mojo), with their memory scopes; no invented general grid barrier.

State, 2026-11-13: the deferral is over (the Apple GPU runs through AIR): examples 430, 440 and 450 show the simdgroup cases and the named refusals on apple_m4.

#### [~] CPU cases {#group-cpu}
Depends: #group-width #group-uniform #group-progress
Refs: 24, 27, 29, 30, 32

Use a real execution model for block barriers or refuse the launch; sequential threads plus an empty barrier are insufficient. Implement or refuse each group operation under a named structured CPU execution model rather than treating an empty barrier as general synchronization.

State, 2026-11-13: the CPU runs block barriers and refuses a collective that some lanes skip, as Apple does (2026-11-13; examples 440, 564, 925).

### [~] Collective edge cases {#group-tests}
Refs: 34, 29, 24, 9

Check partial groups, empty participation, ties and visibility on valid launches, testing divergent barriers through static rejection or a bounded emulator instead of hanging hardware.
