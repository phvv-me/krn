## [ ] Communication providers {#networking}

### [ ] NVIDIA communication {#nvidia-device-communication .contract}
Refs: 155, 157, 156

#### [ ] NCCL host {#nccl-host .contract}
Depends: #device-graphs #comm-lifetime #comm-progress #comm-capability #communication-failures
Refs: 155, 157, 156, 177

#### [ ] NVSHMEM setup {#nvshmem-setup .contract}
Depends: #device-graphs #comm-lifetime #comm-progress #comm-capability
Refs: 155, 157, 156, 178

#### [ ] NVSHMEM device {#nvshmem-device .contract}
Depends: #device-graphs #comm-lifetime #comm-progress #comm-capability #nvshmem-setup #network-admission
Refs: 155, 157, 156

#### [ ] NCCL device {#nccl-device .contract}
Depends: #device-graphs #comm-lifetime #comm-progress #comm-capability #nccl-host #network-admission
Refs: 155, 157, 156

### [ ] AMD communication {#amd-device-communication .contract}

DEFERRED (owner, 2026-11-06): returns with the AMD backend (hip-python and FlyDSL)
Refs: 158, 160

#### [ ] RCCL host {#rccl-host .contract}

DEFERRED (owner, 2026-11-06): returns with the AMD backend (hip-python and FlyDSL)
Depends: #device-graphs #comm-lifetime #comm-progress #comm-capability #hw-amd
Refs: 158, 160

#### [ ] RCCL device {#rccl-device .contract}

DEFERRED (owner, 2026-11-06): returns with the AMD backend (hip-python and FlyDSL)
Depends: #device-graphs #comm-lifetime #comm-progress #comm-capability #hw-amd #rccl-host #network-admission
Refs: 158, 160

#### [ ] rocSHMEM setup {#rocshmem-setup .contract}

DEFERRED (owner, 2026-11-06): returns with the AMD backend (hip-python and FlyDSL)
Depends: #device-graphs #comm-lifetime #comm-progress #comm-capability #hw-amd
Refs: 158, 160

#### [ ] rocSHMEM device {#rocshmem-device .contract}

DEFERRED (owner, 2026-11-06): returns with the AMD backend (hip-python and FlyDSL)
Depends: #device-graphs #comm-lifetime #comm-progress #comm-capability #hw-amd #rocshmem-setup #network-admission
Refs: 158, 160

### [ ] Intel communication {#intel-communication-scope .contract}

DEFERRED (owner, 2026-11-06): returns with the Intel backend (llvmlite SPIR-V)
Depends: #collective-adapters #comm-lifetime #comm-progress #communication-failures #hw-intel
Refs: 161, 162, 163

### [ ] Apple communication {#apple-communication-scope .contract}
Depends: #device-transfer-routes #comm-lifetime #comm-progress #communication-failures
Refs: 179, 105, 242, 32, 243, 40

### [ ] RDMA admission {#network-admission .contract}
Depends: #device-aliases #device-dedup #device-selection #comm-lifetime #comm-progress #communication-failures
Refs: 164
