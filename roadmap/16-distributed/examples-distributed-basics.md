## [ ] Examples {#examples-distributed-basics}

### [ ] Sharded affine {#example-dist-affine}
Depends: #memory-shards #example-case-contract #profile-provider-admission
Refs: 103, 105, 108, 111, 113, 118, 33, 121

### [ ] Explicit transfers {#example-dist-copy}
Depends: #device-transfer-routes #example-case-contract #profile-provider-admission
Refs: 79, 103, 121

### [ ] Mixed graph {#example-dist-graph}
Depends: #heterogeneous-graph #example-case-contract #profile-provider-admission
Refs: 79, 103, 121

### [ ] Group semantics {#example-dist-group}
Depends: #collective-adapters #comm-lifetime #comm-transport-admission #example-case-contract #profile-provider-admission
Refs: 155, 156, 158, 161, 79, 103, 121

### [ ] Rank failure {#example-dist-failure}
Depends: #comm-progress #communication-failures #example-case-contract #profile-provider-admission
Refs: 79, 103, 121, 179, 105, 242, 32, 243, 40

### [ ] Host collective {#example-network-host}
Depends: #collective-adapters #nccl-host #example-case-contract #profile-provider-admission
Refs: 155, 157, 156, 177, 158, 161

### [ ] Remote window {#example-network-device}
Depends: #device-graphs #comm-lifetime #nvshmem-device #example-case-contract #profile-provider-admission
Refs: 155, 157, 156, 79, 103, 121

### [ ] Sharded attention {#example-network-attention}
Depends: #attention-ring #example-case-contract #profile-provider-admission
Refs: 342, 331, 156, 177

### [ ] Distributed shifts {#example-network-contour}
Depends: #ss-distributed-resume #example-case-contract #profile-provider-admission
Refs: 137, 138, 139, 140, 141, 142, 70, 220

### [ ] Sharded top-k {#example-network-head}
Depends: #distributed-selection #example-case-contract #profile-provider-admission
Refs: 460, 458
