## [x] krn.layout {#layouts}

### [x] Storage mapping {#layout-contract .contract}
Refs: 150, 151, 40

Define logical coordinates to byte offsets independently of thread ownership and memory swizzles, keeping contiguous storage as the default.

#### [x] View descriptor {#layout-descriptor .contract}
Refs: 150, 151, 40

Specify shape, byte strides, base offset, accessible byte span, dtype, owner, device and mutability for byte-addressable views while using the separate packing descriptor for sub-byte elements.

```python
# Descriptor example, not a new constructor.
shape = (3, 3)
byte_strides = (28, 8)
byte_offset = 4
# offset(i, j) = 4 + 28*i + 8*j
```

#### [x] Packed storage {#layout-packed-contract .contract}
Refs: 150, 151, 40, 199

Specify storage-unit width, logical element bits, lane or bit offset, packing order, padding and logical shape for sub-byte values instead of rounding fractional-byte strides.

#### [x] Packed writers {#layout-packed-writes .contract}
Depends: #layout-packed-contract
Refs: 150, 151, 40

Assign each packed storage unit to one writer or an explicitly admitted race-free update and reject overlapping read-modify-write stores even when logical element indices differ.

#### [x] Packed admission {#layout-packed-admission .contract}
Depends: #layout-packed-contract
Refs: 150, 151, 40

Admit validated contiguous packed buffers first and reject unsupported packed views, preserving separate storage, conversion, arithmetic and matrix-operation capability results.

#### [x] Packing cases {#layout-packed-cases}
Depends: #layout-packed-admission
Refs: 150, 151, 40, 9

Check odd logical lengths, tail padding, packing-order mismatch and unsupported lane-offset views against an independent decoder before accepting a packed buffer.

#### [x] Address bounds {#layout-bounds .contract}
Depends: #layout-descriptor
Refs: 150, 151, 40

Check rank, integer overflow, alignment and the full reachable address span rather than allocating logical element count alone.

#### [x] Write overlap {#layout-aliasing .contract}
Depends: #layout-descriptor
Refs: 150, 151, 40

Admit read-only broadcast views and reject overlapping writes unless a separate operation defines their ordering and ownership.

#### [x] View or copy {#layout-copy-policy .contract}
Depends: #layout-descriptor
Refs: 150, 151, 40

Make transpose and reshape metadata-only when representable and otherwise require an explicit copy or raise for copy=False.

### [x] Negative strides {#layout-negative .contract}
Depends: #layout-bounds
Refs: 7, 8

Define negative-stride bounds and backend admission separately from positive strides so rejection is explicit until every required lowering supports them.
