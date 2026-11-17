## [ ] Lie groups and manifold linear algebra {#la-manifold-algebra}

Scope is an extensible catalogue of group families and homogeneous spaces. Each entry declares field, dimensions, coordinates, metric, group action, tangent convention, singular set and dtype policy. Group operations belong to groups; Stiefel, Grassmann and flag spaces generally require frame/quotient operations. Use the existing QR, polar/SVD, sparse products and solver gates as building blocks.

### [ ] Orthogonal relations and matrix groups {#la-group-relations}
Depends: #la-basic-gemm #la-qr
Refs: 540, 543, 545

Start with O(n), SO(n), U(n) and SU(n): identity, composition, inverse, action, adjoint and bracket. Test Q*Q = I, determinant constraints where applicable, real skew/complex skew-Hermitian generators, the trace constraint for SU(n), conjugation and the Jacobi identity. Extend via explicit entries for GL/SL, symplectic groups (preserve J), products and semidirect products. Check maps against analytical 2D rotations and small dense SciPy fixtures. Distinguish transpose from conjugate transpose.

### [ ] Lie maps and Jacobians {#la-lie-maps}
Depends: #la-group-relations
Refs: 540, 545

Begin with SO(2), SO(3), SE(2) and SE(3). Specify twist ordering, left/right increments and metric units. Implement exp/log, hat/vee, adjoint and action Jacobians. Use small-angle series and declare branch behavior near pi. Check exp(log(g)) on its domain, inverse/composition, frame equivariance and finite differences of left/right perturbations. Generalize via matrix exp and exp-action with named restrictions on logarithms and disconnected components.

### [ ] Stiefel and Grassmann {#la-frames-subspaces}
Depends: #la-group-relations #full-svd
Refs: 543

Start with real thin frames. Under the embedded Euclidean Stiefel metric, project Z to Z − X sym(XᵀZ); check XᵀΔ + ΔᵀX = 0. On Grassmann, project horizontally as Z − X(XᵀZ). Implement thin-QR/polar retraction, principal angles via singular values of XᵀY, and projection distance. Compare subspaces under X → XQ, including repeated angles and nearly coincident or orthogonal spaces. Add metric-specific exp/log, transport and complex frames only with separate cut-locus and conjugation cases. Compare a subspace optimization step with a reference projector.

### [ ] Partial and full flags {#la-flags}
Depends: #la-frames-subspaces
Refs: 544

Accept strictly increasing dimensions and a block-orthogonal frame representative. Compare each cumulative subspace projector; require idempotence, nesting and invariance under independent changes of basis inside each block. Project skew generators to horizontal off-diagonal blocks for the orthogonal quotient metric. Start with a retraction and objective gradient; gate metric-specific geodesics, logarithms and transport separately. A single nontrivial flag dimension must agree with the Grassmann case. Reject invalid dimensions and record ambiguity when a representative is nonunique.

### [ ] Sparse and mixed-precision geometry {#la-geometry-precision}
Depends: #la-frames-subspaces #sparse-ops #la-refine
Refs: 540, 543, 544, 545

Apply projectors as X(X* v) and sparse generators through operator products. Benchmark thin frames and exp-actions before allocating an n-by-n matrix. Document fill-in when QR, factors or output are dense. Start with f32, then try lower-precision storage with f32 accumulation and reorthogonalization when orthogonality loss exceeds a declared dimension- and dtype-scaled bound. Compare against host float64/complex128 residuals, principal angles and objective gradients. Report bytes, iterations, latency and measured residual by target; refuse unsupported device precision explicitly. First integration workload: fit a k-dimensional subspace to a sparse feature matrix, checking held-out projection error and orthogonality after repeated updates.
