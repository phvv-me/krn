## [~] krn.memory factories {#allocation-contracts}

### [~] Allocation owner {#allocator-contract .contract}
Depends: #device-aliases #device-dedup #device-selection
Refs: 40, 152, 154

### [~] Common factories {#memory-factory-contract .contract}

Use one factory vocabulary for empty, zeros, ones, full, eye and array while validating each device, space, shape and dtype combination.

#### [~] Input storage {#factory-array .contract}
Depends: #allocator-contract #memory-space-names #factory-empty
Refs: 7, 8

#### [~] Torch-like host factories {#host-factories}
Depends: #factory-array #allocator-contract
Refs: 7, 8

#### [~] Storage lifetime {#factory-scope .contract}
Depends: #allocator-contract #memory-space-names #factory-empty
Refs: 7, 8

#### [~] Unsupported storage {#factory-capability .contract}
Depends: #allocator-contract #memory-space-names #factory-fill #factory-eye #factory-array #factory-scope
Refs: 7, 8

### [~] Upload lifetime {#upload-lifetime-audit .verify}
Depends: #async-callbacks #async-cancel #async-threads #device-cache
Refs: 79, 103, 121

### [~] Unified addressability {#memory-unified}
Refs: 63, 103, 105, 113

#### [~] Probe capabilities {#memory-probe}
Refs: 63, 103, 105, 113

#### [-] Preserve ordering {#memory-order}
Refs: 63, 103, 105, 113

#### [-] Offer residency hints {#memory-residency}
Refs: 63, 103, 105, 113

#### [-] Make fallback explicit {#memory-fallback}
Refs: 63, 103, 105, 113

#### [-] Test access transitions {#memory-um-cases}
Refs: 63, 103, 105, 113, 9
