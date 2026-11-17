## [ ] Sparse reference suite {#sparse-reference-suite}

### [ ] Component map {#sparse-suite-map}
Depends: #sparse-formats
Refs: 471

Map required sparse operations to SuiteSparse components such as CHOLMOD, UMFPACK, SPQR and ordering routines, choosing independent references or adapters per component rather than promising a wholesale rewrite.

### [ ] Semiring scope {#sparse-graphblas-scope}
Depends: #sparse-formats #sparse-ops
Refs: 472

Select one bounded GraphBLAS-style semiring operation with explicit identity, duplicate and mask semantics, keeping absent entries distinct from stored zero and from higher-precision exceptions.

### [ ] Reference cases {#sparse-reference-cases}
Depends: #sparse-numeric #sparse-suite-map
Refs: 471, 472

Compare tiny symmetric, unsymmetric, rank-deficient and empty-row cases with the selected licensed reference implementations, recording index width, ordering, factor fill and failure semantics.
