## [ ] Examples {#examples-8}

### [ ] Scaled trailing update {#example-8-1}
Depends: #precision-update #example-case-contract #bench-qualified-envelope
Refs: 124, 126, 128, 9, 253, 35, 191, 190, 194

### [ ] Refined LU solve {#example-8-2}
Depends: #la-lu #refine-gmres #example-case-contract #bench-qualified-envelope
Refs: 124, 126, 128, 9, 253, 35, 191, 190, 194

### [ ] Mixed Cholesky {#example-8-3}
Depends: #refine-classical #la-cholesky #example-case-contract #bench-qualified-envelope
Refs: 124, 126, 128, 9, 253, 35, 191, 190, 194

### [ ] QR and low rank {#example-8-4}
Depends: #lowrank-svd #example-case-contract #bench-qualified-envelope
Refs: 124, 126, 128, 9, 253, 35, 191, 190, 194

### [ ] Forward parity ledger {#example-8-5}
Depends: #la-ledger #la-inverse #full-svd #full-general #extended-ldl #extended-lstsq #example-case-contract #bench-qualified-envelope
Refs: 124, 126, 128, 9, 253, 35, 191, 190, 194

### [ ] Known spectrum {#example-9-1}
Depends: #ss-filter #example-case-contract #bench-qualified-envelope
Refs: 137, 138, 70, 9, 253, 35, 191, 190, 194

### [ ] Generalized SPD pencil {#example-9-2}
Depends: #ss-recover #example-case-contract #bench-qualified-envelope
Refs: 137, 138, 70, 9, 253, 35, 191, 190, 194

### [ ] Clustered spectrum {#example-9-3}
Depends: #ss-probes #ss-filter #example-case-contract #bench-qualified-envelope
Refs: 137, 138, 70, 9, 253, 35, 191, 190, 194

### [ ] Difficult shifts {#example-9-4}
Depends: #ss-refine #ss-difficult #example-case-contract #bench-qualified-envelope
Refs: 137, 138, 70, 9, 253, 35, 191, 190, 194

### [ ] Checkpoint and resume {#example-9-5}
Depends: #ss-resume #example-case-contract #bench-qualified-envelope
Refs: 137, 138, 70, 9, 253, 35, 191, 190, 194
