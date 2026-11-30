## [~] Layout lowering {#layout-lowering-feature}

### [~] Strided ABI {#layout-lowering .contract}

Carry validated byte strides and base offsets through capture, launch descriptors and backend addressing without implicit densification.

#### [x] IR descriptor {#layout-ir-abi .contract}
Depends: #layout-descriptor #layout-packed-contract #layout-packed-writes #layout-packed-admission #layout-packed-cases #layout-bounds #layout-aliasing #layout-copy-policy #ir-grammar

#### [~] CPU addressing {#layout-cpu .contract}
Depends: #layout-descriptor #layout-packed-contract #layout-packed-writes #layout-packed-admission #layout-packed-cases #layout-bounds #layout-aliasing #layout-copy-policy #layout-ir-abi

#### [~] CUDA addressing {#layout-cuda .contract}
Depends: #layout-descriptor #layout-packed-contract #layout-packed-writes #layout-packed-admission #layout-packed-cases #layout-bounds #layout-aliasing #layout-copy-policy #layout-ir-abi

#### [~] Metal addressing {#layout-metal .contract}

DEFERRED (owner, 2026-11-06): returns with the Apple GPU backend (Mojo)
Depends: #layout-descriptor #layout-packed-contract #layout-packed-writes #layout-packed-admission #layout-packed-cases #layout-bounds #layout-aliasing #layout-copy-policy #layout-ir-abi

### [~] Layout transforms {#layout-algebra .contract}
Depends: #layout-ir-abi #layout-cpu #layout-cuda #layout-metal

### [~] Thread mapping {#layout-thread-map .contract}
Depends: #layout-algebra

### [~] Layout case {#num-layout-case}
Depends: #num-native #api-views #example-case-contract #layout-ir-abi #layout-cpu #layout-cuda #layout-metal

### [~] Bounded tile slices {#layout-bounded-slices .contract}
Depends: #layout-ir-abi #layout-algebra
