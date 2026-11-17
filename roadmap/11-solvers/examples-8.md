## [ ] Examples {#examples-8}

### [ ] Scaled trailing update {#example-8-1}
Depends: #precision-update #example-case-contract #bench-qualified-envelope
Refs: 124, 126, 128, 9, 253, 35, 191, 190, 194

Compute D=C−UVᵀ with FP8 operands and FP32 accumulation/state before trying NVFP4.

**Cases.** Measure total and reconstructed-input arithmetic error including preparation time; unavailable target combinations refuse.

**Guide.** Publish a self-contained planned guide at [guides/mixed-algebra/#example-1](https://krn.dev/guides/mixed-algebra/#example-1) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness passes, inspect the generated implementation and qualified profile for this example, compare a semantically matched baseline, and retain the best verified candidate within declared algorithm, precision, memory and search limits.

### [ ] Refined LU solve {#example-8-2}
Depends: #la-lu #refine-gmres #example-case-contract #bench-qualified-envelope
Refs: 124, 126, 128, 9, 253, 35, 191, 190, 194

Solve pivot-requiring batches with selectable update precision and multiple RHS using reusable factors.

**Cases.** Report pre/post-refinement error, factor residual, convergence, actual precision and explicit breakdown.

**Guide.** Publish a self-contained planned guide at [guides/mixed-algebra/#example-2](https://krn.dev/guides/mixed-algebra/#example-2) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness passes, inspect the generated implementation and qualified profile for this example, compare a semantically matched baseline, and retain the best verified candidate within declared algorithm, precision, memory and search limits.

### [ ] Mixed Cholesky {#example-8-3}
Depends: #refine-classical #la-cholesky #example-case-contract #bench-qualified-envelope
Refs: 124, 126, 128, 9, 253, 35, 191, 190, 194

Solve SPD matrices using high-precision panels and low-precision trailing updates.

**Cases.** Sweep controlled conditioning, verify symmetry-preserving scales and report loss of positive definiteness.

**Guide.** Publish a self-contained planned guide at [guides/mixed-algebra/#example-3](https://krn.dev/guides/mixed-algebra/#example-3) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness passes, inspect the generated implementation and qualified profile for this example, compare a semantically matched baseline, and retain the best verified candidate within declared algorithm, precision, memory and search limits.

### [ ] QR and low rank {#example-8-4}
Depends: #lowrank-svd #example-case-contract #bench-qualified-envelope
Refs: 124, 126, 128, 9, 253, 35, 191, 190, 194

Build blocked QR and a distinct randomized rank-r SVD from shared precision-aware products.

**Build.** Integrate the completed blocked QR and randomized rank-r SVD APIs using shared precision-aware products.

**Cases.** Check reconstruction, orthogonality, truncation error and seeded repeatability on slowly decaying spectra.

**Guide.** Publish a self-contained planned guide at [guides/mixed-algebra/#example-4](https://krn.dev/guides/mixed-algebra/#example-4) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness passes, inspect the generated implementation and qualified profile for this example, compare a semantically matched baseline, and retain the best verified candidate within declared algorithm, precision, memory and search limits.

### [ ] Forward parity ledger {#example-8-5}
Depends: #la-ledger #la-inverse #full-svd #full-general #extended-ldl #extended-lstsq #example-case-contract #bench-qualified-envelope
Refs: 124, 126, 128, 9, 253, 35, 191, 190, 194

Run representative full SVD, eig, LDL, inverse and least-squares calls from the pinned torch.linalg inventory.

**Build.** Execute existing full SVD, eig, LDL, inverse and least-squares implementations from the pinned inventory and record pending or refused entries without implementing algorithms inside the example.

**Cases.** Compare values or invariant subspaces as appropriate and expose unsupported operations instead of claiming complete parity.

**Guide.** Publish a self-contained planned guide at [guides/mixed-algebra/#example-5](https://krn.dev/guides/mixed-algebra/#example-5) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness passes, inspect the generated implementation and qualified profile for this example, compare a semantically matched baseline, and retain the best verified candidate within declared algorithm, precision, memory and search limits.

### [ ] Known spectrum {#example-9-1}
Depends: #ss-filter #example-case-contract #bench-qualified-envelope
Refs: 137, 138, 70, 9, 253, 35, 191, 190, 194

Recover selected eigenpairs of a diagonal Hermitian matrix inside a chosen contour.

**Cases.** Compare known eigenvalue counts, residuals and excluded boundary points.

**Guide.** Publish a self-contained planned guide at [guides/contour-solvers/#example-1](https://krn.dev/guides/contour-solvers/#example-1) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness passes, inspect the generated implementation and qualified profile for this example, compare a semantically matched baseline, and retain the best verified candidate within declared algorithm, precision, memory and search limits.

### [ ] Generalized SPD pencil {#example-9-2}
Depends: #ss-recover #example-case-contract #bench-qualified-envelope
Refs: 137, 138, 70, 9, 253, 35, 191, 190, 194

Solve A x=λ B x for Hermitian A and positive-definite B.

**Cases.** Check B-orthogonality and generalized residuals against an independent dense eigensolver.

**Guide.** Publish a self-contained planned guide at [guides/contour-solvers/#example-2](https://krn.dev/guides/contour-solvers/#example-2) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness passes, inspect the generated implementation and qualified profile for this example, compare a semantically matched baseline, and retain the best verified candidate within declared algorithm, precision, memory and search limits.

### [ ] Clustered spectrum {#example-9-3}
Depends: #ss-probes #ss-filter #example-case-contract #bench-qualified-envelope
Refs: 137, 138, 70, 9, 253, 35, 191, 190, 194

Recover a clustered or repeated eigenspace with adaptive probe width and quadrature.

**Cases.** Compare subspaces and rank diagnostics; a small residual alone cannot certify completeness.

**Guide.** Publish a self-contained planned guide at [guides/contour-solvers/#example-3](https://krn.dev/guides/contour-solvers/#example-3) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness passes, inspect the generated implementation and qualified profile for this example, compare a semantically matched baseline, and retain the best verified candidate within declared algorithm, precision, memory and search limits.

### [ ] Difficult shifts {#example-9-4}
Depends: #ss-refine #ss-difficult #example-case-contract #bench-qualified-envelope
Refs: 137, 138, 70, 9, 253, 35, 191, 190, 194

Run a contour close to eigenvalues with deliberately weak low-precision shifted factors.

**Cases.** Exercise dense and an explicitly admitted sparse shifted operator, recording ill-conditioning, stagnation and selected promotion or failure without silently moving the contour.

**Guide.** Publish a self-contained planned guide at [guides/contour-solvers/#example-4](https://krn.dev/guides/contour-solvers/#example-4) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness passes, inspect the generated implementation and qualified profile for this example, compare a semantically matched baseline, and retain the best verified candidate within declared algorithm, precision, memory and search limits.

### [ ] Checkpoint and resume {#example-9-5}
Depends: #ss-resume #example-case-contract #bench-qualified-envelope
Refs: 137, 138, 70, 9, 253, 35, 191, 190, 194

Resume a single-device contour solve from durable node checkpoints; distributed scheduling follows in M12.

**Build.** Checkpoint and resume contour-node solves on one admitted device, preserving each completed contribution exactly once without requiring multi-device transport.

**Cases.** Interrupt after a completed node and before a durable receipt, then resume and compare the final residuals and node contribution set with an uninterrupted run; changed input or contour identity must refuse reuse.

**Guide.** Publish a self-contained planned guide at [guides/contour-solvers/#example-5](https://krn.dev/guides/contour-solvers/#example-5) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness passes, inspect the generated implementation and qualified profile for this example, compare a semantically matched baseline, and retain the best verified candidate within declared algorithm, precision, memory and search limits.
