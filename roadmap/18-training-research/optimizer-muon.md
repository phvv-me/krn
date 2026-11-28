## [ ] Muon research {#optimizer-muon}
Gate: Approximate Muon, polar-SVD and QR alternatives are separately named algorithms.

### [ ] Muon update {#muon-newton-schulz}
Depends: #acc-defaults #la-basic-gemm #optim-state-contract
Refs: 495, 492

### [ ] Muon routing {#muon-parameter-groups}
Depends: #optim-adamw #muon-newton-schulz
Refs: 495, 492

### [ ] Per-head Muon {#muon-head-specialization}
Depends: #layout-ir-abi #muon-parameter-groups
Refs: 496, 497

### [ ] Polar reference {#muon-polar-reference}
Depends: #muon-newton-schulz
Refs: 495, 231

### [ ] Factorization variants {#muon-factor-ablation .research}
Depends: #research-admission #bench-qualified-envelope #la-basic-lu #qr-portable #muon-polar-reference
Refs: 495, 492, 231, 497
