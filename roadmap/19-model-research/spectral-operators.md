## [ ] Research operators {#spectral-operators}
Gate: Declare the mathematical operator and its higher-order derivative support before solving.

### [ ] Subspace methods {#spectral-source-study .research}

### [ ] Higher derivatives {#spectral-higher-order}
Depends: #torch-interop-checks

### [ ] Operator {#spectral-operator .research}
Depends: #torch-interop-checks #sparse-operator #spectral-source-study

### [ ] Vector products {#spectral-hvp .research}
Depends: #spectral-higher-order #spectral-operator
