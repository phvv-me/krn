## [ ] Communication providers {#networking}

### [ ] NVIDIA communication {#nvidia-device-communication .contract}
Refs: 155, 157, 156

Qualify Python host setup and JIT device calls for NCCL and NVSHMEM as separate adapters with symmetric-memory and version requirements.

#### [ ] NCCL host {#nccl-host .contract}
Depends: #device-graphs #comm-lifetime #comm-progress #comm-capability #communication-failures
Refs: 155, 157, 156, 177

Prefer nccl4py with the matching CUDA extra for host communicator and collective setup, verifying admitted Python versions and keeping device linkage separate.

#### [ ] NVSHMEM setup {#nvshmem-setup .contract}
Depends: #device-graphs #comm-lifetime #comm-progress #comm-capability
Refs: 155, 157, 156, 178

Use NVSHMEM4Py for processing-element bootstrap and symmetric allocation after verifying native NVSHMEM, CUDA and Python compatibility, correcting stale upstream example spellings before execution.

#### [ ] NVSHMEM device {#nvshmem-device .contract}
Depends: #device-graphs #comm-lifetime #comm-progress #comm-capability #nvshmem-setup #network-admission
Refs: 155, 157, 156

Link device put and signal operations and verify source reuse plus remote visibility on an admitted topology.

#### [ ] NCCL device {#nccl-device .contract}
Depends: #device-graphs #comm-lifetime #comm-progress #comm-capability #nccl-host #network-admission
Refs: 155, 157, 156

Probe supported device communication capabilities and verify a minimal device-initiated operation after host window and communicator setup.

### [ ] AMD communication {#amd-device-communication .contract}

DEFERRED (owner, 2026-11-06): returns with the AMD backend (hip-python and FlyDSL)
Refs: 158, 160

Qualify RCCL host collectives and experimental device APIs separately from rocSHMEM device operations without assuming wire compatibility with NVIDIA.

#### [ ] RCCL host {#rccl-host .contract}

DEFERRED (owner, 2026-11-06): returns with the AMD backend (hip-python and FlyDSL)
Depends: #device-graphs #comm-lifetime #comm-progress #comm-capability #hw-amd
Refs: 158, 160

Verify host collective results, streams and failure handling on an owned or separately approved AMD system.

#### [ ] RCCL device {#rccl-device .contract}

DEFERRED (owner, 2026-11-06): returns with the AMD backend (hip-python and FlyDSL)
Depends: #device-graphs #comm-lifetime #comm-progress #comm-capability #hw-amd #rccl-host #network-admission
Refs: 158, 160

Measure the documented device API including any host proxy progress and label the actual data and control paths.

#### [ ] rocSHMEM setup {#rocshmem-setup .contract}

DEFERRED (owner, 2026-11-06): returns with the AMD backend (hip-python and FlyDSL)
Depends: #device-graphs #comm-lifetime #comm-progress #comm-capability #hw-amd
Refs: 158, 160

Initialize processing elements, symmetric heaps and progress resources on admitted AMD hardware before device communication.

#### [ ] rocSHMEM device {#rocshmem-device .contract}

DEFERRED (owner, 2026-11-06): returns with the AMD backend (hip-python and FlyDSL)
Depends: #device-graphs #comm-lifetime #comm-progress #comm-capability #hw-amd #rocshmem-setup #network-admission
Refs: 158, 160

Verify symmetric-memory put, get and completion against the selected ROCm version and admitted network.

### [ ] Intel communication {#intel-communication-scope .contract}

DEFERRED (owner, 2026-11-06): returns with the Intel backend (llvmlite SPIR-V)
Depends: #collective-adapters #comm-lifetime #comm-progress #communication-failures #hw-intel
Refs: 161, 162, 163

Implement the documented oneCCL host API on device buffers and withhold in-kernel claims until a callable device ABI and progress contract are verified.

### [ ] Apple communication {#apple-communication-scope .contract}
Depends: #device-transfer-routes #comm-lifetime #comm-progress #communication-failures
Refs: 179, 105, 242, 32, 243, 40

Use explicit host-mediated transfers and completion until a documented supported device networking path is admitted. Define progress owner, failure timeout, cancellation granularity, source-reuse and remote-visibility postconditions and what happens to the device context after a fault.

### [ ] RDMA admission {#network-admission .contract}
Depends: #device-aliases #device-dedup #device-selection #comm-lifetime #comm-progress #communication-failures
Refs: 164

Probe NIC, GPU, topology, driver, registration and transport support before advertising RDMA or direct peer access.
