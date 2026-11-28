## [x] krn.layout {#layouts}

### [x] Storage mapping {#layout-contract .contract}
Refs: 150, 151, 40

#### [x] View descriptor {#layout-descriptor .contract}
Refs: 150, 151, 40

#### [x] Packed storage {#layout-packed-contract .contract}
Refs: 150, 151, 40, 199

#### [x] Packed writers {#layout-packed-writes .contract}
Depends: #layout-packed-contract
Refs: 150, 151, 40

#### [x] Packed admission {#layout-packed-admission .contract}
Depends: #layout-packed-contract
Refs: 150, 151, 40

#### [x] Packing cases {#layout-packed-cases}
Depends: #layout-packed-admission
Refs: 150, 151, 40, 9

#### [x] Address bounds {#layout-bounds .contract}
Depends: #layout-descriptor
Refs: 150, 151, 40

#### [x] Write overlap {#layout-aliasing .contract}
Depends: #layout-descriptor
Refs: 150, 151, 40

#### [x] View or copy {#layout-copy-policy .contract}
Depends: #layout-descriptor
Refs: 150, 151, 40

### [x] Negative strides {#layout-negative .contract}
Depends: #layout-bounds
Refs: 7, 8
