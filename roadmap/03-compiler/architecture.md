## [~] Compiler boundaries {#architecture}
Gate: Review the existing compiler before adding new execution models; retain the public Python contract.

### [~] Stable semantic IR {#arch-contract}
Refs: 4, 61

Keep dtype/shape/layout, effects, address spaces, synchronization and numerical requirements explicit. Target lowering must preserve them or explain refusal.

### [x] Compiler reuse review {#hw-reuse}
Refs: 50, 51, 52, 53, 54, 61

Compare CUDA Tile/MLIR, cuTile, CuTe DSL, FlyDSL, TileLang and Tilus against concrete gaps; check semantics, dependency cost and licenses before adoption.

### [-] Bounded comparison {#arch-probe}
Refs: 7, 8, 409, 410, 411, 412

Compare the existing affine, row-reduction and transpose pilot through direct compilation, Mojo and TileLang on the same admitted owned device before a bounded matrix-update trial; distinguish upstream-native references from generated krn adapters and record installation, cold compilation, diagnostics, contract fidelity and steady execution.

Triage, 2026-11-12: retired. Mojo is deferred until AMD access and TileLang is a deferred later backend (route.md rows), so the comparison's premise is gone. Caution: #arch-probe is a Depends of examples-12.md:55 in M15, so that link must be re-pointed on retirement.

### [-] Integration boundary {#arch-choice}
Refs: 61, 409, 410, 413

Retain krn ownership of Python capture, semantic contracts and evidence while choosing a small default compiler path per target from measured adapter trials; compare the maintenance saved by a Mojo-only route against translation work, compiler/runtime coupling, feature gaps and the cost of adding a second route without treating upstream source access as a stable integration API.

Triage, 2026-11-12: retired. roadmap/route.md (2026-11-06, updated 2026-11-08) fixes the direct routes (NVVM, AIR), the tile routes (cuTile, CuTe), Mojo only with AMD, and defers Triton, TileLang, WGSL and MLIR. No open item depends on this one.

### [~] Compiler and execution {#done-compiler}
Refs: 7, 8

Historical implementation inventory; requalify the named paths at the current revision before claiming support. Typed capture, automatic geometry, emulator and CUDA execution; matrix lowering and explained refusals.

### [~] Language audit {#architecture-mojo .contract}
Refs: 148, 149, 150

Review Mojo phase boundaries against krn ownership, value semantics, generic specialization, layouts and diagnostics, recording a concrete omission or a reason to exclude each item.

#### [~] Maturity contracts {#architecture-maturity .contract}
Refs: 148, 149, 150

Give each public feature a versioned stable, experimental or planned contract with supported cases and a migration rule rather than implying parser support is execution support.

#### [~] Generic boundaries {#architecture-generics .contract}
Refs: 148, 149, 150

Separate compile-time type and shape parameters from runtime scalar values and bound specialization growth without silently erasing requested precision.

#### [~] Borrowed views {#architecture-borrows .contract}
Refs: 148, 149, 150

Specify aliasing, mutation and lifetime of views across launches and asynchronous completion without requiring users to learn a vendor ownership model.

### [~] Route inventory {#architecture-route-inventory}
Depends: #arch-contract
Refs: 409, 411, 414

Classify each candidate as frontend, lowering compiler, execution bridge, device runtime or vendor library before comparing it, recording the entire versioned path rather than treating CUDA Python, Helion and Mojo as equivalent layers.
