## [ ] Research operators {#spectral-operators}
Gate: Declare the mathematical operator and its higher-order derivative support before solving.

### [ ] Subspace methods {#spectral-source-study .research}
Refs: 503, 497, 504

### [ ] Higher derivatives {#spectral-higher-order}
Depends: #torch-interop-checks
Refs: 505, 506

### [ ] Operator {#spectral-operator .research}
Depends: #torch-interop-checks #sparse-operator #spectral-source-study
Refs: 505, 507, 508

### [ ] Vector products {#spectral-hvp .research}
Depends: #spectral-higher-order #spectral-operator
Refs: 505, 507
