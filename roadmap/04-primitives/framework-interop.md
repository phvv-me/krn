## [~] Framework memory {#framework-interop}

### [~] DLPack exchange {#framework-memory .contract}
Depends: #allocator-contract #layout-ir-abi #layout-cpu #layout-cuda #layout-metal
Refs: 40

### [~] Pool coexistence {#allocator-coexistence .contract}
Depends: #framework-memory
Refs: 152, 153, 154

### [~] Immutable inputs {#allocator-jax .contract}
Depends: #framework-memory
Refs: 79, 103, 121

### [!] Optional MAX integration {#mod-interop-trial .research}
Refs: 183, 184, 185

#### [ ] Adapter proposal {#mod-interop-boundary .research}
Depends: #mod-source-boundary
Refs: 183, 184, 185

#### [!] Tensor ownership {#mod-interop-lifetime .verify}
Depends: #framework-memory #mod-interop-boundary
Refs: 183, 184, 185

### [~] One negotiated array protocol {#array-protocol .research}
Depends: #host-factories #framework-memory #allocator-contract
Refs: 7, 8
