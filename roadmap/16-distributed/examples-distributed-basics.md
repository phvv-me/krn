## [ ] Examples {#examples-distributed-basics}

### [ ] Sharded affine {#example-dist-affine}
Depends: #memory-shards #example-case-contract #profile-provider-admission
Refs: 103, 105, 108, 111, 113, 118, 33, 121

Partition a tiny affine transform across two admitted endpoints and explicitly gather the result.

**Cases.** For x=\[0,1,2,3], y=2\*x+1 must be \[1,3,5,7] after uneven partition \[1,3]; a single-endpoint fixture checks math but does not certify a multi-device run.

**Guide.** Publish a self-contained planned guide at [guides/distributed-basics/#example-1](https://krn.dev/guides/distributed-basics/#example-1) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness, compare compilation, memory and total execution cost against the same declared reference using a qualified profiler and a bounded optimization budget.

### [ ] Explicit transfers {#example-dist-copy}
Depends: #device-transfer-routes #example-case-contract #profile-provider-admission
Refs: 79, 103, 121

Copy between declared endpoints and expose whether the route is peer or host-staged.

**Cases.** Copy \[2,3] and verify destination values only after completion; premature reuse and wrong-device stream binding are rejected.

**Guide.** Publish a self-contained planned guide at [guides/distributed-basics/#example-2](https://krn.dev/guides/distributed-basics/#example-2) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness, compare compilation, memory and total execution cost against the same declared reference using a qualified profiler and a bounded optimization budget.

### [ ] Mixed graph {#example-dist-graph}
Depends: #heterogeneous-graph #example-case-contract #profile-provider-admission
Refs: 79, 103, 121

Compose separately compiled endpoint kernels through explicit transfer and event edges.

**Cases.** Apply +1 then \*2 to \[1,2] on two endpoints to obtain \[4,6], including a CPU/GPU path when available.

**Guide.** Publish a self-contained planned guide at [guides/distributed-basics/#example-3](https://krn.dev/guides/distributed-basics/#example-3) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness, compare compilation, memory and total execution cost against the same declared reference using a qualified profiler and a bounded optimization budget.

### [ ] Group semantics {#example-dist-group}
Depends: #collective-adapters #comm-lifetime #comm-transport-admission #example-case-contract #profile-provider-admission
Refs: 155, 156, 158, 161, 79, 103, 121

Verify group identity and completion semantics with a bounded host-side reference adapter before provider admission.

**Cases.** Two ranks contributing \[1,2] and \[3,4] yield sum \[4,6]; mismatched membership, dtype or operation fails without indefinite waiting.

**Guide.** Publish a self-contained planned guide at [guides/distributed-basics/#example-4](https://krn.dev/guides/distributed-basics/#example-4) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness, compare compilation, memory and total execution cost against the same declared reference using a qualified profiler and a bounded optimization budget.

### [ ] Rank failure {#example-dist-failure}
Depends: #comm-progress #communication-failures #example-case-contract #profile-provider-admission
Refs: 79, 103, 121, 179, 105, 242, 32, 243, 40

Exercise bounded failure handling and resource retention for a two-endpoint operation.

**Cases.** A scripted lost rank produces a diagnosed incomplete result and no success receipt; resources remain retained or quarantined until safe release.

**Guide.** Publish a self-contained planned guide at [guides/distributed-basics/#example-5](https://krn.dev/guides/distributed-basics/#example-5) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness, compare compilation, memory and total execution cost against the same declared reference using a qualified profiler and a bounded optimization budget.

### [ ] Host collective {#example-network-host}
Depends: #collective-adapters #nccl-host #example-case-contract #profile-provider-admission
Refs: 155, 157, 156, 177, 158, 161

Run one admitted provider collective with ranks and explicit stream completion.

**Cases.** Rank buffers \[1,2] and \[3,4] reduce to \[4,6]; two-rank execution is required for a provider receipt.

**Guide.** Publish a self-contained planned guide at [guides/device-networking/#example-1](https://krn.dev/guides/device-networking/#example-1) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness, compare compilation, memory and total execution cost against the same declared reference using a qualified profiler and a bounded optimization budget.

### [ ] Remote window {#example-network-device}
Depends: #device-graphs #comm-lifetime #nvshmem-device #example-case-contract #profile-provider-admission
Refs: 155, 157, 156, 79, 103, 121

Qualify one device put/signal/wait path and its window lifetime.

**Cases.** The receiver reads the sent value only after the admitted remote-visibility event; an unsupported device ABI fails before launch.

**Guide.** Publish a self-contained planned guide at [guides/device-networking/#example-2](https://krn.dev/guides/device-networking/#example-2) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness, compare compilation, memory and total execution cost against the same declared reference using a qualified profiler and a bounded optimization budget.

### [ ] Sharded attention {#example-network-attention}
Depends: #attention-ring #example-case-contract #profile-provider-admission
Refs: 342, 331, 156, 177

Compare a qualified distributed attention operation with one-device attention.

**Cases.** Uneven and empty KV shards reproduce the declared reference and lost-rank handling completes within its bound.

**Guide.** Publish a self-contained planned guide at [guides/device-networking/#example-3](https://krn.dev/guides/device-networking/#example-3) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness, compare compilation, memory and total execution cost against the same declared reference using a qualified profiler and a bounded optimization budget.

### [ ] Distributed shifts {#example-network-contour}
Depends: #ss-distributed-resume #example-case-contract #profile-provider-admission
Refs: 137, 138, 139, 140, 141, 142, 70, 220

Distribute admitted contour solves without double-applying resumed contributions.

**Cases.** Inject one lost worker; recovered nodes preserve identity and reproduce the single-process moment sum within the contract.

**Guide.** Publish a self-contained planned guide at [guides/device-networking/#example-4](https://krn.dev/guides/device-networking/#example-4) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness, compare compilation, memory and total execution cost against the same declared reference using a qualified profiler and a bounded optimization budget.

### [ ] Sharded top-k {#example-network-head}
Depends: #distributed-selection #example-case-contract #profile-provider-admission
Refs: 460, 458

Merge disjoint vocabulary candidates by global ID and declared score order.

**Cases.** Shard candidates with tied scores use the same global tie rule as the unsharded result; a missing shard cannot yield a complete result.

**Guide.** Publish a self-contained planned guide at [guides/device-networking/#example-5](https://krn.dev/guides/device-networking/#example-5) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness, compare compilation, memory and total execution cost against the same declared reference using a qualified profiler and a bounded optimization budget.
