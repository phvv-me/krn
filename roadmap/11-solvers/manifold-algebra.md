## [ ] Lie groups and manifold linear algebra {#la-manifold-algebra}

Scope is an extensible catalogue of group families and homogeneous spaces. Each entry declares field, dimensions, coordinates, metric, group action, tangent convention, singular set and dtype policy. Group operations belong to groups; Stiefel, Grassmann and flag spaces generally require frame/quotient operations. Use the existing QR, polar/SVD, sparse products and solver gates as building blocks.

### [ ] Orthogonal relations and matrix groups {#la-group-relations}
Depends: #la-basic-gemm #la-qr

### [ ] Lie maps and Jacobians {#la-lie-maps}
Depends: #la-group-relations

### [ ] Stiefel and Grassmann {#la-frames-subspaces}
Depends: #la-group-relations #full-svd

### [ ] Partial and full flags {#la-flags}
Depends: #la-frames-subspaces

### [ ] Sparse and mixed-precision geometry {#la-geometry-precision}
Depends: #la-frames-subspaces #sparse-ops #la-refine
