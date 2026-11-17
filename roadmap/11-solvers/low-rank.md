## [ ] Selected spectra {#low-rank}
Refs: 135, 136

### [ ] Blocked QR {#lowrank-qr}

Keep Householder construction and sensitive norms in higher precision while testing low-precision trailing updates for orthogonality and reconstruction.

#### [ ] Householder kernels {#qr-portable}
Depends: #la-basic-gemm #la-basic-norm
Refs: 135, 136, 229, 230

Implement portable blocked Householder QR with stable norms and orthogonality/reconstruction checks. Implement a bounded real Householder QR slice with stable reflector construction and explicit full/reduced shape before adding blocked, complex and pivoted variants.

- zero column
- large/small scale
- tall/wide input
- orthogonality
- reconstruction

Randomized-SVD paper is not an adequate sole reference for baseline QR.

#### [ ] Mixed updates {#qr-mixed}
Depends: #precision-update #qr-portable
Refs: 135, 136

Add selectable low-precision reflector updates to the verified Householder implementation and report their extra error.

### [ ] Randomized SVD {#lowrank-svd}
Depends: #random-stream #la-svd #qr-portable
Refs: 135, 136, 231

Expose rank, oversampling, seed and power iteration controls for a distinct approximate SVD with high-precision orthogonalization and a small projected SVD. Separate ordinary randomized SVD from optional mixed-update acceleration so the baseline depends on stable QR, small SVD and seeded probes only.

### [ ] Selected eigenpairs {#lowrank-eigen}
Depends: #la-reuse #decomposition-reproducibility #qr-portable
Refs: 135, 136

Build block subspace and shift-invert methods with residual and subspace convergence criteria rather than claiming a fast solve supplies a full eigendecomposition.

### [ ] Conditioning {#lowrank-conditioning}
Refs: 135, 136

Avoid normal-equation SVD shortcuts and test clustered values, rank deficiency and slow spectral decay with independent references.
