## [ ] Lie groups and manifold linear algebra {#la-manifold-algebra}

Scope is an extensible catalogue of group families and homogeneous spaces. Each entry declares field, dimensions, coordinates, metric, group action, tangent convention, singular set and dtype policy. Group operations belong to groups; Stiefel, Grassmann and flag spaces generally require frame/quotient operations. Use the existing QR, polar/SVD, sparse products and solver gates as building blocks.

### [ ] Orthogonal relations and matrix groups {#la-group-relations}
Depends: #la-basic-gemm #la-qr
Refs: 540, 543, 545

### [ ] Lie maps and Jacobians {#la-lie-maps}
Depends: #la-group-relations
Refs: 540, 545

### [ ] Stiefel and Grassmann {#la-frames-subspaces}
Depends: #la-group-relations #full-svd
Refs: 543

### [ ] Partial and full flags {#la-flags}
Depends: #la-frames-subspaces
Refs: 544

### [ ] Sparse and mixed-precision geometry {#la-geometry-precision}
Depends: #la-frames-subspaces #sparse-ops #la-refine
Refs: 540, 543, 544, 545
