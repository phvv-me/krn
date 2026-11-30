## [ ] Recurrent programs {#recurrent-programs}
Gate: Separate weight sharing, token recurrence, associative scan and physical kernel fusion.

### [ ] Reference {#recurrent-reference .research}
Depends: #callable-effects #scan-affine-contract

### [ ] Sphere {#recurrent-sphere .research}
Depends: #acc-defaults #checked-error-boundary #torch-interop-checks

### [ ] Backward {#recurrent-backward .research}
Depends: #torch-interop-checks #recurrent-reference #recurrent-sphere

### [ ] Accumulate {#recurrent-accumulate .research}
Depends: #optim-state-contract #muon-polar-reference #recurrent-backward

### [ ] Scan {#recurrent-scan .research}
Depends: #scan-affine-contract #recurrent-reference
