## [ ] Scientific library coverage {#science-library-coverage}

Goal: port widely used numerical operations directly to krn. Use existing semantics in M1 and the forward-operation ledger in M11. Proposed discovery paths include `krn.math.stats`, `krn.math.lattices` and `krn.math.manifolds`; preserve `krn.la` as the owner of factorizations. Select names after an executable example establishes what belongs together.

### [ ] Inventory upstream operations and semantics {#science-port-inventory}
Depends: #la-ledger
Refs: 539, 540, 541, 542

### [ ] Statistics and streaming reductions {#science-stats}
Depends: #science-port-inventory
Refs: 539, 540

### [ ] Integer lattices and orthogonalization {#science-integer-lattices}
Depends: #la-qr
Refs: 546, 536
