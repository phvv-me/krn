## [ ] Spectral experiments {#spectral-applications}
Gate: Budget HVPs, basis vectors and complex shifted solves; full-model dense Hessians are not the default.

### [ ] Extreme {#spectral-extreme .research}
Depends: #acc-defaults #la-qr #spectral-hvp #spectral-memory

### [ ] Density {#spectral-density .research}
Depends: #spectral-hvp #spectral-extreme #spectral-memory

### [ ] Contour {#spectral-contour .research}
Depends: #spectral-shifted-path #ss-complex #ss-filter #spectral-hvp #spectral-extreme #spectral-memory

### [ ] Memory {#spectral-memory .research}
Depends: #hw-access-ledger #spectral-operator

### [ ] Subspace {#spectral-subspace .research}
Depends: #research-admission #lowrank-svd #optim-state-contract #spectral-extreme #spectral-memory

### [ ] Quantization {#spectral-quantization .research}
Depends: #research-admission #quant-integer-i8 #spectral-operator

### [ ] Integration {#spectral-integration .research}
Depends: #torch-interop-checks #spectral-hvp
