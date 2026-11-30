## [ ] Multi-device contracts {#distributed-foundations}

### [ ] Sharded memory {#memory-shards}
Depends: #execution-model #async-callbacks #async-cancel #async-threads #device-transfer-routes

### [ ] Transfer routes {#device-transfer-routes .contract}
Depends: #execution-model #async-callbacks #async-cancel #async-threads #device-cache #layout-ir-abi

### [ ] Mixed device graph {#heterogeneous-graph .contract}
Depends: #device-transfer-routes

### [ ] Communication contract {#collective-adapters .contract}
Depends: #device-aliases #device-dedup #device-selection

### [ ] Remote lifetime {#comm-lifetime .contract}
Depends: #collective-adapters

### [ ] Progress contract {#comm-progress .contract}
Depends: #collective-adapters

### [ ] Device requirement {#comm-capability .contract}
Depends: #collective-adapters

### [ ] Communication failures {#communication-failures .verify}
Depends: #collective-adapters

### [ ] Processes and external APIs {#cuda-interop .research}

### [ ] Transport admission {#comm-transport-admission .contract}
Depends: #device-transfer-routes #collective-adapters #comm-lifetime #comm-progress #communication-failures
