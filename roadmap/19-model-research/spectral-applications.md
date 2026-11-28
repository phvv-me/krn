## [ ] Spectral experiments {#spectral-applications}
Gate: Budget HVPs, basis vectors and complex shifted solves; full-model dense Hessians are not the default.

### [ ] Extreme {#spectral-extreme .research}
Depends: #acc-defaults #la-qr #spectral-hvp #spectral-memory
Refs: 507, 509

### [ ] Density {#spectral-density .research}
Depends: #spectral-hvp #spectral-extreme #spectral-memory
Refs: 509

### [ ] Contour {#spectral-contour .research}
Depends: #spectral-shifted-path #ss-complex #ss-filter #spectral-hvp #spectral-extreme #spectral-memory
Refs: 70, 507

### [ ] Memory {#spectral-memory .research}
Depends: #hw-access-ledger #spectral-operator
Refs: 507, 505

### [ ] Subspace {#spectral-subspace .research}
Depends: #research-admission #lowrank-svd #optim-state-contract #spectral-extreme #spectral-memory
Refs: 508, 490

### [ ] Quantization {#spectral-quantization .research}
Depends: #research-admission #quant-integer-i8 #spectral-operator
Refs: 510

### [ ] Integration {#spectral-integration .research}
Depends: #torch-interop-checks #spectral-hvp
Refs: 505, 507
