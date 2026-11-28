## [ ] Scientific functions {#scientific-math}

### [ ] Unscaled example {#special-i0}
Depends: #special-function-domains
Refs: 210, 211

### [ ] Scaled example {#special-i0e}
Depends: #special-function-domains
Refs: 212

### [ ] Integrate trapezoid {#integrate-trapezoid}
Depends: #acc-family-contract #math-oracles #scientific-surface-ledger
Refs: 213, 197

### [ ] Integrate fixed {#integrate-fixed}
Depends: #acc-family-contract #api-capture-effects #math-oracles #scientific-surface-ledger
Refs: 214, 215

### [ ] Integrate adaptive study {#integrate-adaptive-study .research}
Depends: #scientific-surface-ledger #integrate-fixed
Refs: 215, 222

### [ ] Special function domains {#special-function-domains}
Depends: #math-surface #math-oracles #scientific-surface-ledger
Refs: 236, 404

### [ ] Callable quadrature {#integrate-callback}
Depends: #callable-effects #integrate-fixed
Refs: 214, 222

### [ ] Probability primitives {#probability-primitives .research}
Depends: #special-function-domains
Refs: 407, 236

### [ ] Masked convolution {#science-convolution .research}
Depends: #math-oracles
Refs: 405

### [ ] Irregular spectra {#science-periodogram .research}
Depends: #la-basic-gemm #la-basic-norm #la-reuse
Refs: 406

### [ ] Scaled special function {#lesson-4-2}
Depends: #math-oracles #special-i0 #special-i0e
Refs: 212

### [ ] Integration preserves sample order {#lesson-4-3}
Depends: #acc-family-contract #integrate-trapezoid
Refs: 213
