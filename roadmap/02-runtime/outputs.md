## [~] krn.types.tensor — Returned arrays {#outputs}
Gate: Requires shape/type contracts and runtime ownership. Prefer returned results; explicit out remains for reuse, interop and mutation.

### [~] Define result semantics {#return-contract .contract}

Register scalars, tiles, host scalars and owned device arrays are distinct. [Public design](https://krn.dev/language/tensors/outputs/).

#### [~] CPU results {#return-cpu-marshalling}
Depends: #return-allocation #error-output-decision
Refs: 7, 8

#### [~] CUDA results {#return-cuda-marshalling}
Depends: #return-allocation #error-output-decision #device-stream-validation
Refs: 7, 8

#### [-] Metal results {#return-metal-marshalling}

DEFERRED (owner, 2026-11-06): returns with the Apple GPU backend (Mojo)
Depends: #return-allocation #error-output-decision #device-stream-validation
Refs: 7, 8

#### [~] Preserve Python return {#return-python .contract}
Refs: 7

#### [~] Return tuples and reductions {#return-structure .contract}
Refs: 7, 8, 318, 319

#### [~] Allocation vocabulary {#return-factory}
Depends: #return-metadata
Refs: 7, 8

### [~] Own asynchronous results {#return-lifetime}

Retain inputs, results and scratch until completion, including cancellation and cross-stream consumers.

#### [ ] Reuse buffers {#return-pools}
Refs: 79

#### [~] Protect retained graph outputs {#return-graphs}
Refs: 80

#### [ ] Handle data-dependent shapes {#return-dynamic .research}
Refs: 7, 8

### [ ] Index through items, not launch geometry {#items-index-migration}
Depends: #items-ownership #tooling-example-folders

### [~] Array math methods {#output-fluent-array .contract}
Refs: 234, 218

### [~] Tile support inventory {#tile-current-scope}
Refs: 150, 64
