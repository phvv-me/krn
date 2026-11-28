## [~] Prefix scans {#prefix-scans}
Gate: These generic primitives unlock state-space models and remain independent of neural-network packages.

### [x] Affine composition {#scan-affine-contract}
Depends: #callable-effects #group-width
Refs: 435, 438

### [x] Serial oracle {#scan-serial-oracle}
Depends: #scan-affine-contract
Refs: 436, 438

### [x] Segment boundaries {#scan-segmented}
Depends: #group-uniform #scan-serial-oracle
Refs: 436, 438

### [~] Cooperative scan {#scan-tree}
Depends: #group-progress #reduce-repeatable #scan-segmented
Refs: 435, 437

### [~] Scan evidence {#scan-qualification .verify}
Depends: #scan-serial-oracle #scan-tree
Refs: 436, 438

### [~] Scan and compaction {#lesson-2-focused-1}
Depends: #group-cuda #group-hip #group-sycl #group-metal #group-cpu
Refs: 262
