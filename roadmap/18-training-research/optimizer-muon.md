## [ ] Muon research {#optimizer-muon}
Gate: Approximate Muon, polar-SVD and QR alternatives are separately named algorithms.

### [ ] Muon update {#muon-newton-schulz}
Depends: #acc-defaults #la-basic-gemm #optim-state-contract

### [ ] Muon routing {#muon-parameter-groups}
Depends: #optim-adamw #muon-newton-schulz

### [ ] Per-head Muon {#muon-head-specialization}
Depends: #layout-ir-abi #muon-parameter-groups

### [ ] Polar reference {#muon-polar-reference}
Depends: #muon-newton-schulz

### [ ] Factorization variants {#muon-factor-ablation .research}
Depends: #research-admission #bench-qualified-envelope #la-basic-lu #qr-portable #muon-polar-reference
