## [ ] Block linear algebra {#block-linalg}
Gate: The dense routines of krn.la run once per small block of a tile, as block templates (`x.inv[4, 4]()`, `x.solve[4, 4](b)`), fused with the surrounding chain, with the same accuracy contract as the whole-matrix routine.
Depends: #block-map-typing #basic-linalg
Files: src/krn/frontend/blocks.py, src/krn/lib/, src/krn/_internals/nvvm/, tests/linalg/test_block_linalg.py

### [ ] Block factor templates {#block-la-factor}
Depends: #block-map-typing #la-basic-lu #la-basic-cholesky

### [ ] Block solve {#block-la-solve}
Depends: #block-la-factor #la-basic-trsm

### [ ] Block SVD and eigenvalues {#block-la-svd .research}
Depends: #block-la-factor
