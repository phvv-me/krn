## [ ] Multi-device contracts {#distributed-foundations}

### [ ] Sharded memory {#memory-shards}
Depends: #execution-model #async-callbacks #async-cancel #async-threads #device-transfer-routes
Refs: 103, 105, 108, 111, 113, 118, 33, 121

### [ ] Transfer routes {#device-transfer-routes .contract}
Depends: #execution-model #async-callbacks #async-cancel #async-threads #device-cache #layout-ir-abi
Refs: 79, 103, 121

### [ ] Mixed device graph {#heterogeneous-graph .contract}
Depends: #device-transfer-routes
Refs: 79, 103, 121

### [ ] Communication contract {#collective-adapters .contract}
Depends: #device-aliases #device-dedup #device-selection
Refs: 155, 156, 158, 161

### [ ] Remote lifetime {#comm-lifetime .contract}
Depends: #collective-adapters
Refs: 79, 103, 121

### [ ] Progress contract {#comm-progress .contract}
Depends: #collective-adapters
Refs: 79, 103, 121

### [ ] Device requirement {#comm-capability .contract}
Depends: #collective-adapters
Refs: 79, 103, 121

### [ ] Communication failures {#communication-failures .verify}
Depends: #collective-adapters
Refs: 179, 105, 242, 32, 243, 40

### [ ] Processes and external APIs {#cuda-interop .research}
Refs: 40, 86, 85

### [ ] Transport admission {#comm-transport-admission .contract}
Depends: #device-transfer-routes #collective-adapters #comm-lifetime #comm-progress #communication-failures
Refs: 179, 105, 242, 32, 243, 40
