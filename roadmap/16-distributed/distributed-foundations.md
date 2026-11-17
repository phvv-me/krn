## [ ] Multi-device contracts {#distributed-foundations}

### [ ] Sharded memory {#memory-shards}
Depends: #execution-model #async-callbacks #async-cancel #async-threads #device-transfer-routes
Refs: 103, 105, 108, 111, 113, 118, 33, 121

Start distributed memory with explicit placement, host-staged transfers and completion, then admit measured peer routes without implicit cross-vendor coherence. Preserve the former M5 sharded capstone: partition an integer affine batch between two owned endpoints, transfer explicitly and concatenate the exact single-process result; reject unsupported routes and record staging.

### [ ] Transfer routes {#device-transfer-routes .contract}
Depends: #execution-model #async-callbacks #async-cancel #async-threads #device-cache #layout-ir-abi
Refs: 79, 103, 121

Compare physical source and destination identities before eliding a transfer and select an admitted peer or host-staged route with explicit completion. Admit the selected endpoint pair using its actual layout/ABI and completion receipts; CUDA, Metal and every other vendor need not all be implemented before one route works.

### [ ] Mixed device graph {#heterogeneous-graph .contract}
Depends: #device-transfer-routes
Refs: 79, 103, 121

Run separately compiled kernels on two admitted CPU/GPU endpoints with explicit transfer and event edges, adding Intel GPU execution after its backend qualification instead of claiming a cross-vendor native kernel.

```python
# Proposed host orchestration
# CPU 0 -> Intel iGPU -> NVIDIA GPU
# Each arrow owns transfer and completion requirements.
# Aliases come from discovery; GPU order is not assumed.
```

### [ ] Communication contract {#collective-adapters .contract}
Depends: #device-aliases #device-dedup #device-selection
Refs: 155, 156, 158, 161

Define ranks, groups, reductions, failure states and completion semantics for compatible provider groups while keeping bridge operations explicit. Separate rank/process identity and communicator generation from local device ordinals, and validate operation sequence, membership, dtype/count, empty ranks and in-place alias rules within documented provider detection limits.

### [ ] Remote lifetime {#comm-lifetime .contract}
Depends: #collective-adapters
Refs: 79, 103, 121

Require host-created ranks, windows and symmetric allocations to outlive every participating kernel and pending remote operation.

### [ ] Progress contract {#comm-progress .contract}
Depends: #collective-adapters
Refs: 79, 103, 121

Admit supported progress protocols, bound host waits and retain resources until device completion or quarantine the failed context when safe cancellation is unavailable.

### [ ] Device requirement {#comm-capability .contract}
Depends: #collective-adapters
Refs: 79, 103, 121

Raise when an explicit in-kernel operation lacks device-callable support and allow host staging only under a separately declared host-graph contract.

### [ ] Communication failures {#communication-failures .verify}
Depends: #collective-adapters
Refs: 179, 105, 242, 32, 243, 40

Test rank loss, timeout, cancellation, partial completion and stale window reuse with bounded cleanup and no silent numerical fallback. Define progress owner, failure timeout, cancellation granularity, source-reuse and remote-visibility postconditions and what happens to the device context after a fault.

### [ ] Processes and external APIs {#cuda-interop .research}
Refs: 40, 86, 85

Prioritize tensor/stream interchange. IPC needs shared-allocation and process-crash rules; graphics interop waits for a consumer.

### [ ] Transport admission {#comm-transport-admission .contract}
Depends: #device-transfer-routes #collective-adapters #comm-lifetime #comm-progress #communication-failures
Refs: 179, 105, 242, 32, 243, 40

Qualify an executable two-endpoint adapter with actual buffer transfers, group completion, bounded failure and source-reuse receipts before distributed application claims; a host-mediated route is valid when declared, while a simulated rank fixture does not certify a provider or device pair.
