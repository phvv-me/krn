## [~] Layout lowering {#layout-lowering-feature}

### [~] Strided ABI {#layout-lowering .contract}

Carry validated byte strides and base offsets through capture, launch descriptors and backend addressing without implicit densification.

#### [x] IR descriptor {#layout-ir-abi .contract}
Depends: #layout-descriptor #layout-packed-contract #layout-packed-writes #layout-packed-admission #layout-packed-cases #layout-bounds #layout-aliasing #layout-copy-policy #ir-grammar
Refs: 61, 32, 26

#### [~] CPU addressing {#layout-cpu .contract}
Depends: #layout-descriptor #layout-packed-contract #layout-packed-writes #layout-packed-admission #layout-packed-cases #layout-bounds #layout-aliasing #layout-copy-policy #layout-ir-abi
Refs: 61, 32, 26

#### [~] CUDA addressing {#layout-cuda .contract}
Depends: #layout-descriptor #layout-packed-contract #layout-packed-writes #layout-packed-admission #layout-packed-cases #layout-bounds #layout-aliasing #layout-copy-policy #layout-ir-abi
Refs: 61, 32, 26

#### [~] Metal addressing {#layout-metal .contract}

DEFERRED (owner, 2026-11-06): returns with the Apple GPU backend (Mojo)
Depends: #layout-descriptor #layout-packed-contract #layout-packed-writes #layout-packed-admission #layout-packed-cases #layout-bounds #layout-aliasing #layout-copy-policy #layout-ir-abi
Refs: 61, 32, 26

### [~] Layout transforms {#layout-algebra .contract}
Depends: #layout-ir-abi #layout-cpu #layout-cuda #layout-metal
Refs: 150

### [~] Thread mapping {#layout-thread-map .contract}
Depends: #layout-algebra
Refs: 199, 150

### [~] Layout case {#num-layout-case}
Depends: #num-native #api-views #example-case-contract #layout-ir-abi #layout-cpu #layout-cuda #layout-metal
Refs: 150, 40

### [~] Bounded tile slices {#layout-bounded-slices .contract}
Depends: #layout-ir-abi #layout-algebra
Refs: 150
