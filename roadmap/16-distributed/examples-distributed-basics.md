## [ ] Examples {#examples-distributed-basics}

### [ ] Sharded affine {#example-dist-affine}
Depends: #memory-shards #example-case-contract #profile-provider-admission

### [ ] Explicit transfers {#example-dist-copy}
Depends: #device-transfer-routes #example-case-contract #profile-provider-admission

### [ ] Mixed graph {#example-dist-graph}
Depends: #heterogeneous-graph #example-case-contract #profile-provider-admission

### [ ] Group semantics {#example-dist-group}
Depends: #collective-adapters #comm-lifetime #comm-transport-admission #example-case-contract #profile-provider-admission

### [ ] Rank failure {#example-dist-failure}
Depends: #comm-progress #communication-failures #example-case-contract #profile-provider-admission

### [ ] Host collective {#example-network-host}
Depends: #collective-adapters #nccl-host #example-case-contract #profile-provider-admission

### [ ] Remote window {#example-network-device}
Depends: #device-graphs #comm-lifetime #nvshmem-device #example-case-contract #profile-provider-admission

### [ ] Sharded attention {#example-network-attention}
Depends: #attention-ring #example-case-contract #profile-provider-admission

### [ ] Distributed shifts {#example-network-contour}
Depends: #ss-distributed-resume #example-case-contract #profile-provider-admission

### [ ] Sharded top-k {#example-network-head}
Depends: #distributed-selection #example-case-contract #profile-provider-admission
