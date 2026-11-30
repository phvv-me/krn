## [~] krn.memory factories {#allocation-contracts}

### [~] Allocation owner {#allocator-contract .contract}
Depends: #device-aliases #device-dedup #device-selection

### [x] Space names {#memory-space-names .contract}

### [~] Common factories {#memory-factory-contract .contract}

Use one factory vocabulary for empty, zeros, ones, full, eye and array while validating each device, space, shape and dtype combination.

#### [x] Uninitialized storage {#factory-empty .contract}
Depends: #allocator-contract #memory-space-names

#### [x] Initialized storage {#factory-fill .contract}
Depends: #allocator-contract #memory-space-names #factory-empty

#### [x] Identity storage {#factory-eye .contract}
Depends: #allocator-contract #memory-space-names #factory-fill

#### [~] Input storage {#factory-array .contract}
Depends: #allocator-contract #memory-space-names #factory-empty

#### [~] Torch-like host factories {#host-factories}
Depends: #factory-array #allocator-contract

#### [~] Storage lifetime {#factory-scope .contract}
Depends: #allocator-contract #memory-space-names #factory-empty

#### [~] Unsupported storage {#factory-capability .contract}
Depends: #allocator-contract #memory-space-names #factory-fill #factory-eye #factory-array #factory-scope

### [x] Global output capability {#factory-global-output .contract}
Depends: #allocator-contract #memory-space-names

### [x] Startup settings {#allocator-env .contract}

### [~] Upload lifetime {#upload-lifetime-audit .verify}
Depends: #async-callbacks #async-cancel #async-threads #device-cache

### [~] Unified addressability {#memory-unified}

#### [~] Probe capabilities {#memory-probe}

#### [-] Preserve ordering {#memory-order}

#### [-] Offer residency hints {#memory-residency}

#### [-] Make fallback explicit {#memory-fallback}

#### [-] Test access transitions {#memory-um-cases}
