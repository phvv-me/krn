## [ ] Communication providers {#networking}

### [ ] NVIDIA communication {#nvidia-device-communication .contract}

#### [ ] NCCL host {#nccl-host .contract}
Depends: #device-graphs #comm-lifetime #comm-progress #comm-capability #communication-failures

#### [ ] NVSHMEM setup {#nvshmem-setup .contract}
Depends: #device-graphs #comm-lifetime #comm-progress #comm-capability

#### [ ] NVSHMEM device {#nvshmem-device .contract}
Depends: #device-graphs #comm-lifetime #comm-progress #comm-capability #nvshmem-setup #network-admission

#### [ ] NCCL device {#nccl-device .contract}
Depends: #device-graphs #comm-lifetime #comm-progress #comm-capability #nccl-host #network-admission

### [ ] AMD communication {#amd-device-communication .contract}

DEFERRED (owner, 2026-11-06): returns with the AMD backend (hip-python and FlyDSL)

#### [ ] RCCL host {#rccl-host .contract}

DEFERRED (owner, 2026-11-06): returns with the AMD backend (hip-python and FlyDSL)
Depends: #device-graphs #comm-lifetime #comm-progress #comm-capability #hw-amd

#### [ ] RCCL device {#rccl-device .contract}

DEFERRED (owner, 2026-11-06): returns with the AMD backend (hip-python and FlyDSL)
Depends: #device-graphs #comm-lifetime #comm-progress #comm-capability #hw-amd #rccl-host #network-admission

#### [ ] rocSHMEM setup {#rocshmem-setup .contract}

DEFERRED (owner, 2026-11-06): returns with the AMD backend (hip-python and FlyDSL)
Depends: #device-graphs #comm-lifetime #comm-progress #comm-capability #hw-amd

#### [ ] rocSHMEM device {#rocshmem-device .contract}

DEFERRED (owner, 2026-11-06): returns with the AMD backend (hip-python and FlyDSL)
Depends: #device-graphs #comm-lifetime #comm-progress #comm-capability #hw-amd #rocshmem-setup #network-admission

### [ ] Intel communication {#intel-communication-scope .contract}

DEFERRED (owner, 2026-11-06): returns with the Intel backend (llvmlite SPIR-V)
Depends: #collective-adapters #comm-lifetime #comm-progress #communication-failures #hw-intel

### [ ] Apple communication {#apple-communication-scope .contract}
Depends: #device-transfer-routes #comm-lifetime #comm-progress #communication-failures

### [ ] RDMA admission {#network-admission .contract}
Depends: #device-aliases #device-dedup #device-selection #comm-lifetime #comm-progress #communication-failures
