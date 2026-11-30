## [x] krn.layout {#layouts}

### [x] Storage mapping {#layout-contract .contract}

#### [x] View descriptor {#layout-descriptor .contract}

#### [x] Packed storage {#layout-packed-contract .contract}

#### [x] Packed writers {#layout-packed-writes .contract}
Depends: #layout-packed-contract

#### [x] Packed admission {#layout-packed-admission .contract}
Depends: #layout-packed-contract

#### [x] Packing cases {#layout-packed-cases}
Depends: #layout-packed-admission

#### [x] Address bounds {#layout-bounds .contract}
Depends: #layout-descriptor

#### [x] Write overlap {#layout-aliasing .contract}
Depends: #layout-descriptor

#### [x] View or copy {#layout-copy-policy .contract}
Depends: #layout-descriptor

### [x] Negative strides {#layout-negative .contract}
Depends: #layout-bounds
