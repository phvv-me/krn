## [~] Framework memory {#framework-interop}

### [~] DLPack exchange {#framework-memory .contract}
Depends: #allocator-contract #layout-ir-abi #layout-cpu #layout-cuda #layout-metal

### [~] Pool coexistence {#allocator-coexistence .contract}
Depends: #framework-memory

### [~] Immutable inputs {#allocator-jax .contract}
Depends: #framework-memory

### [!] Optional MAX integration {#mod-interop-trial .research}

#### [ ] Adapter proposal {#mod-interop-boundary .research}
Depends: #mod-source-boundary

#### [!] Tensor ownership {#mod-interop-lifetime .verify}
Depends: #framework-memory #mod-interop-boundary

### [~] One negotiated array protocol {#array-protocol .research}
Depends: #host-factories #framework-memory #allocator-contract
