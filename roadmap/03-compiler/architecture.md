## [~] Compiler boundaries {#architecture}
Gate: Review the existing compiler before adding new execution models; retain the public Python contract.

### [~] Stable semantic IR {#arch-contract}
Refs: 4, 61

### [x] Compiler reuse review {#hw-reuse}
Refs: 50, 51, 52, 53, 54, 61

### [-] Bounded comparison {#arch-probe}
Refs: 7, 8, 409, 410, 411, 412

### [-] Integration boundary {#arch-choice}
Refs: 61, 409, 410, 413

### [~] Compiler and execution {#done-compiler}
Refs: 7, 8

### [~] Language audit {#architecture-mojo .contract}
Refs: 148, 149, 150

#### [~] Maturity contracts {#architecture-maturity .contract}
Refs: 148, 149, 150

#### [~] Generic boundaries {#architecture-generics .contract}
Refs: 148, 149, 150

#### [~] Borrowed views {#architecture-borrows .contract}
Refs: 148, 149, 150

### [~] Route inventory {#architecture-route-inventory}
Depends: #arch-contract
Refs: 409, 411, 414
