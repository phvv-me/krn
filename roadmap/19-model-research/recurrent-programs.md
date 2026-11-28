## [ ] Recurrent programs {#recurrent-programs}
Gate: Separate weight sharing, token recurrence, associative scan and physical kernel fusion.

### [ ] Reference {#recurrent-reference .research}
Depends: #callable-effects #scan-affine-contract
Refs: 511, 435, 512

### [ ] Sphere {#recurrent-sphere .research}
Depends: #acc-defaults #checked-error-boundary #torch-interop-checks
Refs: 513, 518

### [ ] Backward {#recurrent-backward .research}
Depends: #torch-interop-checks #recurrent-reference #recurrent-sphere
Refs: 511, 505

### [ ] Accumulate {#recurrent-accumulate .research}
Depends: #optim-state-contract #muon-polar-reference #recurrent-backward
Refs: 511, 519

### [ ] Scan {#recurrent-scan .research}
Depends: #scan-affine-contract #recurrent-reference
Refs: 435, 512
