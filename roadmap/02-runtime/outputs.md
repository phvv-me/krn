## [~] krn.types.tensor — Returned arrays {#outputs}
Gate: Requires shape/type contracts and runtime ownership. Prefer returned results; explicit out remains for reuse, interop and mutation.

### [~] Define result semantics {#return-contract .contract}

Register scalars, tiles, host scalars and owned device arrays are distinct. [Public design](https://krn.dev/language/tensors/outputs/).

#### [x] Explicit output writes {#return-map}
Depends: #return-cpu-marshalling #return-cuda-marshalling
Refs: 7, 8

#### [x] First return slice {#return-grammar-decision .contract}
Refs: 7, 8

#### [x] Return grammar {#return-grammar .contract}
Depends: #return-grammar-decision #items-ownership
Refs: 7, 8

#### [x] Output plan {#return-plan}
Depends: #return-grammar #return-metadata #factory-global-output
Refs: 7, 8

#### [x] Result handles {#return-handles}
Depends: #return-plan #return-space-contract
Refs: 7, 8

#### [x] Complete writes {#return-write-proof}
Depends: #return-grammar #items-ownership
Refs: 7, 8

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

#### [x] Infer output metadata {#return-metadata}
Refs: 7, 8

#### [x] Allocate once {#return-allocation}
Depends: #return-plan #return-handles #return-write-proof #return-metadata #return-space-contract #factory-empty #factory-scope #factory-global-output
Refs: 7, 8

#### [~] Return tuples and reductions {#return-structure .contract}
Refs: 7, 8, 318, 319

#### [~] Allocation vocabulary {#return-factory}
Depends: #return-metadata
Refs: 7, 8

#### [x] Async initialization {#return-async-copy}
Depends: #async-callbacks #async-cancel #async-threads #return-allocation
Refs: 7, 8

### [~] Own asynchronous results {#return-lifetime}

Retain inputs, results and scratch until completion, including cancellation and cross-stream consumers.

#### [ ] Reuse buffers {#return-pools}
Refs: 79

#### [~] Protect retained graph outputs {#return-graphs}
Refs: 80

#### [ ] Handle data-dependent shapes {#return-dynamic .research}
Refs: 7, 8

### [x] Acceptance cases {#return-cases}
Depends: #return-map #return-pools #return-graphs #return-dynamic
Refs: 7, 8, 9

### [x] Output spaces {#return-space-contract}
Refs: 7, 8

### [x] Iteration ownership {#items-ownership .contract}
Refs: 7, 8

### [ ] Index through items, not launch geometry {#items-index-migration}
Depends: #items-ownership #tooling-example-folders

### [~] Array math methods {#output-fluent-array .contract}
Refs: 234, 218

### [~] Tile support inventory {#tile-current-scope}
Refs: 150, 64

### [x] Array and tile mutation {#lesson-1-focused-1}
Depends: #return-cases
Refs: 261
