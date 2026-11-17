## [ ] Examples {#examples-7}

### [ ] Sparse conversion {#example-7-1}
Depends: #sparse-formats #example-case-contract #bench-qualified-envelope
Refs: 116, 117, 100, 9, 253, 35, 191, 190, 194

Convert duplicate-containing COO data into canonical CSR.

**Cases.** Check empty rows, index widths, duplicate policy and round-trip dense values.

**Guide.** Publish a self-contained planned guide at [guides/sparse-algebra/#example-1](https://krn.dev/guides/sparse-algebra/#example-1) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness passes, inspect the generated implementation and qualified profile for this example, compare a semantically matched baseline, and retain the best verified candidate within declared algorithm, precision, memory and search limits.

### [ ] Sparse product {#example-7-2}
Depends: #sparse-ops #example-case-contract #bench-qualified-envelope
Refs: 116, 117, 100, 9, 253, 35, 191, 190, 194

Compute SpMV and SpMM with skewed row lengths and multiple RHS.

**Cases.** Compare dense references and record floating accumulation sensitivity separately from structural correctness.

**Guide.** Publish a self-contained planned guide at [guides/sparse-algebra/#example-2](https://krn.dev/guides/sparse-algebra/#example-2) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness passes, inspect the generated implementation and qualified profile for this example, compare a semantically matched baseline, and retain the best verified candidate within declared algorithm, precision, memory and search limits.

### [ ] Preconditioned CG {#example-7-3}
Depends: #sparse-cg #sparse-jacobi #example-case-contract #bench-qualified-envelope
Refs: 116, 117, 100, 9, 253, 35, 191, 190, 194

Solve a generated SPD sparse system with and without diagonal preconditioning.

**Cases.** Record true residual, setup cost and iterations and exercise a constructed negative-curvature or breakdown case without claiming CG certifies arbitrary inputs as SPD.

**Guide.** Publish a self-contained planned guide at [guides/sparse-algebra/#example-3](https://krn.dev/guides/sparse-algebra/#example-3) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness passes, inspect the generated implementation and qualified profile for this example, compare a semantically matched baseline, and retain the best verified candidate within declared algorithm, precision, memory and search limits.

### [ ] Restarted GMRES {#example-7-4}
Depends: #sparse-ops #sparse-gmres #example-case-contract #bench-qualified-envelope
Refs: 116, 117, 100, 9, 253, 35, 191, 190, 194

Solve a nonsymmetric sparse system with a bounded Krylov basis.

**Cases.** Exercise convergence, stagnation, restart and zero RHS without silently changing tolerances.

**Guide.** Publish a self-contained planned guide at [guides/sparse-algebra/#example-4](https://krn.dev/guides/sparse-algebra/#example-4) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness passes, inspect the generated implementation and qualified profile for this example, compare a semantically matched baseline, and retain the best verified candidate within declared algorithm, precision, memory and search limits.

### [ ] Pattern reuse {#example-7-5}
Depends: #sparse-direct #example-case-contract #bench-qualified-envelope
Refs: 116, 117, 100, 9, 253, 35, 191, 190, 194

Reuse symbolic analysis for changed values on an unchanged sparse pattern.

**Cases.** Reject pattern changes and compare fresh versus reused numeric factorization results.

**Guide.** Publish a self-contained planned guide at [guides/sparse-algebra/#example-5](https://krn.dev/guides/sparse-algebra/#example-5) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness passes, inspect the generated implementation and qualified profile for this example, compare a semantically matched baseline, and retain the best verified candidate within declared algorithm, precision, memory and search limits.

### [ ] Exact neighbors {#example-10-1}
Depends: #ann-exact #example-case-contract #bench-qualified-envelope
Refs: 48, 49, 238, 239, 240, 9, 253, 35, 191, 190, 194

Compute top-k neighbors for a small reference corpus under explicit distance and tie rules.

**Cases.** Check empty queries, duplicate vectors and deterministic tie ordering. Specify NaN/Inf rejection or ordering, k>N behavior, empty datasets, stable tie keys, distance accumulation precision and independent exact oracle.

**Guide.** Publish a self-contained planned guide at [guides/vector-search/#example-1](https://krn.dev/guides/vector-search/#example-1) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness passes, inspect the generated implementation and qualified profile for this example, compare a semantically matched baseline, and retain the best verified candidate within declared algorithm, precision, memory and search limits.

### [ ] IVF recall {#example-10-2}
Depends: #ann-ivf-base #ann-ivf-train #example-case-contract #bench-qualified-envelope
Refs: 48, 49, 9, 253, 35, 191, 190, 194

Build IVF with trained coarse centroids and tune probe count against exact neighbors.

**Cases.** Report held-out recall, build cost, latency and memory rather than only best-case throughput.

**Guide.** Publish a self-contained planned guide at [guides/vector-search/#example-2](https://krn.dev/guides/vector-search/#example-2) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness passes, inspect the generated implementation and qualified profile for this example, compare a semantically matched baseline, and retain the best verified candidate within declared algorithm, precision, memory and search limits.

### [ ] RaBitQ codec {#example-10-3}
Depends: #ann-ivf #example-case-contract #bench-qualified-envelope
Refs: 49, 238, 239, 240, 9, 48, 253, 35, 191, 190, 194

Encode residual vectors and search an IVF–RaBitQ index with its required correction terms.

**Build.** Encode residual vectors and search an IVF–RaBitQ index with its required correction terms. Separate original RaBitQ mathematics from the newer GPU IVF-RaBitQ pipeline; pin training/rotation seeds, padding dimension, correction metadata, bit layout and held-out distribution shifts.

**Cases.** Separate compression error, candidate recall and reranking accuracy on shifted query distributions. Separate original RaBitQ mathematics from the newer GPU IVF-RaBitQ pipeline; pin training/rotation seeds, padding dimension, correction metadata, bit layout and held-out distribution shifts.

**Guide.** Publish a self-contained planned guide at [guides/vector-search/#example-3](https://krn.dev/guides/vector-search/#example-3) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness passes, inspect the generated implementation and qualified profile for this example, compare a semantically matched baseline, and retain the best verified candidate within declared algorithm, precision, memory and search limits.

### [ ] Graph search {#example-10-4}
Depends: #ann-graph #example-case-contract #bench-qualified-envelope
Refs: 49, 238, 239, 240, 48, 9, 253, 35, 191, 190, 194

Build and query a CAGRA-style graph with bounded traversal state.

**Build.** Build and query a CAGRA-style graph with bounded traversal state. Split graph build, connectivity/refinement, bounded traversal and top-k into independently testable kernels; specify graph degree, visited-state capacity and candidate budget.

**Cases.** Check disconnected regions, visited-set capacity, concurrency and recall against exact search.

**Guide.** Publish a self-contained planned guide at [guides/vector-search/#example-4](https://krn.dev/guides/vector-search/#example-4) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness passes, inspect the generated implementation and qualified profile for this example, compare a semantically matched baseline, and retain the best verified candidate within declared algorithm, precision, memory and search limits.

### [ ] Index lifecycle {#example-10-5}
Depends: #ann-db #decision-index-lifecycle #example-case-contract #bench-qualified-envelope
Refs: 238, 239, 48, 49, 253, 35, 191, 190, 194

Persist and reload records with stable IDs and versioned metadata; exercise mutations only if the accepted lifecycle admits them.

**Build.** Build an index persistence example for the accepted snapshot or mutable-index contract, preserving stable IDs and versioned metadata.

**Cases.** Verify corruption, interrupted writes and schema compatibility against the accepted index lifecycle, adding update/delete visibility cases only when mutation is admitted.

**Guide.** Publish a self-contained planned guide at [guides/vector-search/#example-5](https://krn.dev/guides/vector-search/#example-5) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness passes, inspect the generated implementation and qualified profile for this example, compare a semantically matched baseline, and retain the best verified candidate within declared algorithm, precision, memory and search limits.
