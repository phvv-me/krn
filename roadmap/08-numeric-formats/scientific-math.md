## [ ] Scientific functions {#scientific-math}

### [ ] Unscaled example {#special-i0}
Depends: #special-function-domains

### [ ] Scaled example {#special-i0e}
Depends: #special-function-domains

### [ ] Integrate trapezoid {#integrate-trapezoid}
Depends: #acc-family-contract #math-oracles #scientific-surface-ledger

### [ ] Integrate fixed {#integrate-fixed}
Depends: #acc-family-contract #api-capture-effects #math-oracles #scientific-surface-ledger

### [ ] Integrate adaptive study {#integrate-adaptive-study .research}
Depends: #scientific-surface-ledger #integrate-fixed

### [ ] Special function domains {#special-function-domains}
Depends: #math-surface #math-oracles #scientific-surface-ledger

### [ ] Callable quadrature {#integrate-callback}
Depends: #callable-effects #integrate-fixed

### [ ] Probability primitives {#probability-primitives .research}
Depends: #special-function-domains

### [ ] Masked convolution {#science-convolution .research}
Depends: #math-oracles

### [ ] Irregular spectra {#science-periodogram .research}
Depends: #la-basic-gemm #la-basic-norm #la-reuse

### [ ] Scaled special function {#lesson-4-2}
Depends: #math-oracles #special-i0 #special-i0e

### [ ] Integration preserves sample order {#lesson-4-3}
Depends: #acc-family-contract #integrate-trapezoid
