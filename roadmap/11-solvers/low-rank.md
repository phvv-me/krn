## [ ] Selected spectra {#low-rank}
Refs: 135, 136

### [ ] Blocked QR {#lowrank-qr}

Keep Householder construction and sensitive norms in higher precision while testing low-precision trailing updates for orthogonality and reconstruction.

#### [ ] Householder kernels {#qr-portable}
Depends: #la-basic-gemm #la-basic-norm
Refs: 135, 136, 229, 230

#### [ ] Mixed updates {#qr-mixed}
Depends: #precision-update #qr-portable
Refs: 135, 136

### [ ] Randomized SVD {#lowrank-svd}
Depends: #random-stream #la-svd #qr-portable
Refs: 135, 136, 231

### [ ] Selected eigenpairs {#lowrank-eigen}
Depends: #la-reuse #decomposition-reproducibility #qr-portable
Refs: 135, 136

### [ ] Conditioning {#lowrank-conditioning}
Refs: 135, 136
