## [ ] Scientific library coverage {#science-library-coverage}

Goal: port widely used numerical operations directly to krn. Use existing semantics in M1 and the forward-operation ledger in M11. Proposed discovery paths include `krn.math.stats`, `krn.math.lattices` and `krn.math.manifolds`; preserve `krn.linalg` as the owner of factorizations. Select names after an executable example establishes what belongs together.

### [ ] Inventory upstream operations and semantics {#science-port-inventory}
Depends: #la-ledger
Refs: 539, 540, 541, 542

Pin the five upstream versions. Enumerate documented public operations by family, starting with the rows below. Give each upstream spelling a canonical krn operation, owner, semantic differences, fixture and status (planned, partial, verified on named targets, or outside scope with reason). Count aliases once in the canonical ledger; report both upstream coverage and canonical coverage with denominators. Publish a percentage only after recording the inventory version and supported signatures. Track framework services such as autograd, compilation and query planning separately from numerical kernel coverage.

| Surface | First direct krn slice | Next slice and observable differences |
|---|---|---|
| NumPy | broadcast, gather, sum, matmul | batched solve, sort and indexing; check promotion, axis, strided/empty input |
| SciPy | CSR matvec and triangular solve | distributions, sparse iterative solves, expm; verify residuals, tails and convergence |
| Torch | reductions and linear via the optional dispatcher | sparse linear, normalization, backward; compare gradients, accumulation and device placement |
| JAX | array primitives for matmul and reduction | batch and differentiate an admitted primitive under jit; verify tracer shapes, dtype configuration and gradients |
| Polars | nullable column arithmetic, filter and take | grouped aggregates, joins and strings; preserve validity, null vs NaN, ordering and duplicate keys |

### [ ] Statistics and streaming reductions {#science-stats}
Depends: #science-port-inventory
Refs: 539, 540

Start with count, weighted/unweighted mean, variance (explicit correction) and covariance. Merge chunk summaries with numerically stable pairwise updates; test empty and singleton samples, constant columns, missing data and cancellation. In sparse matrices implicit zeros count as observations unless an explicit mask excludes them. Check centered covariance against a dense float64 oracle without materializing centered sparse input. Record input, accumulator and output dtypes separately. Extend to quantiles, CDF/log-CDF and inverse CDF only with defined interpolation, endpoints and tail error.

### [ ] Integer lattices and orthogonalization {#science-integer-lattices}
Depends: #la-qr
Refs: 546, 536

First implement a full-rank row-basis contract: Gram matrix, Gram–Schmidt data, nearest-plane approximation and LLL size reduction. Preserve a unimodular integer change-of-basis certificate; verify exactly that the transformed basis equals its product with the original and that the certificate has determinant ±1. Compare small nearest-plane results with enumerated closest vectors and record approximation gaps. Test ties, rank deficiency and overflow. Keep integer certificates exact even when estimating Gram–Schmidt coefficients at lower precision; recompute at higher precision on ambiguous decisions. Sparse input may fill in: measure intermediate density and bound workspace. The E8P inference codebook in #quant-lattice-e8 has its own representation and acceptance tests.
