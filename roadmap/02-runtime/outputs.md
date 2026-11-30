## [~] krn.types.tensor — Returned arrays {#outputs}
Gate: Requires shape/type contracts and runtime ownership. Prefer returned results; explicit out remains for reuse, interop and mutation.

### [~] Define result semantics {#return-contract .contract}

Register scalars, tiles, host scalars and owned device arrays are distinct. [Public design](https://krn.dev/language/tensors/outputs/).

#### [x] Explicit output writes {#return-map}
Depends: #return-cpu-marshalling #return-cuda-marshalling

#### [x] First return slice {#return-grammar-decision .contract}

#### [x] Return grammar {#return-grammar .contract}
Depends: #return-grammar-decision #items-ownership

#### [x] Output plan {#return-plan}
Depends: #return-grammar #return-metadata #factory-global-output

#### [x] Result handles {#return-handles}
Depends: #return-plan #return-space-contract

#### [x] Complete writes {#return-write-proof}
Depends: #return-grammar #items-ownership

#### [~] CPU results {#return-cpu-marshalling}
Depends: #return-allocation #error-output-decision

#### [~] CUDA results {#return-cuda-marshalling}
Depends: #return-allocation #error-output-decision #device-stream-validation

#### [-] Metal results {#return-metal-marshalling}

DEFERRED (owner, 2026-11-06): returns with the Apple GPU backend (Mojo)
Depends: #return-allocation #error-output-decision #device-stream-validation

#### [~] Preserve Python return {#return-python .contract}

#### [x] Infer output metadata {#return-metadata}

#### [x] Allocate once {#return-allocation}
Depends: #return-plan #return-handles #return-write-proof #return-metadata #return-space-contract #factory-empty #factory-scope #factory-global-output

#### [~] Return tuples and reductions {#return-structure .contract}

#### [~] Allocation vocabulary {#return-factory}
Depends: #return-metadata

#### [x] Async initialization {#return-async-copy}
Depends: #async-callbacks #async-cancel #async-threads #return-allocation

### [~] Own asynchronous results {#return-lifetime}

Retain inputs, results and scratch until completion, including cancellation and cross-stream consumers.

#### [ ] Reuse buffers {#return-pools}

#### [~] Protect retained graph outputs {#return-graphs}

#### [ ] Handle data-dependent shapes {#return-dynamic .research}

### [x] Acceptance cases {#return-cases}
Depends: #return-map #return-pools #return-graphs #return-dynamic

### [x] Output spaces {#return-space-contract}

### [x] Iteration ownership {#items-ownership .contract}

### [ ] Index through items, not launch geometry {#items-index-migration}
Depends: #items-ownership #tooling-example-folders

### [~] Array math methods {#output-fluent-array .contract}

### [~] Tile support inventory {#tile-current-scope}

### [x] Array and tile mutation {#lesson-1-focused-1}
Depends: #return-cases
