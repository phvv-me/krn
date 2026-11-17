## [ ] Scientific functions {#scientific-math}

### [ ] Unscaled example {#special-i0}
Depends: #special-function-domains
Refs: 210, 211

Use i0 as one representative unscaled special-function case with symmetry, i0(0), branch-transition and large-argument checks; it does not gate dense algebra, unrelated functions or neural kernels.

### [ ] Scaled example {#special-i0e}
Depends: #special-function-domains
Refs: 212

Use i0e as the matching scaled-form case, computing it directly when unscaled i0 would overflow; apply the same design review to other scaled or logarithmic families.

### [ ] Integrate trapezoid {#integrate-trapezoid}
Depends: #acc-family-contract #math-oracles #scientific-surface-ledger
Refs: 213, 197

Implement sampled trapezoidal integration over one declared axis with explicit x order, dtype/acc semantics and empty/single-sample behavior.

- decreasing x preserves orientation
- nonuniform x is not sorted
- constant/linear analytic integrals
- ragged batch
- zero-length interval

### [ ] Integrate fixed {#integrate-fixed}
Depends: #acc-family-contract #api-capture-effects #math-oracles #scientific-surface-ledger
Refs: 214, 215

Implement bounded fixed-order quadrature from explicit nodes and weights over a vectorized compiled integrand.

- polynomial exactness within rounding bounds
- reversed limits
- vector-valued output
- unsupported callback capture

### [ ] Integrate adaptive study {#integrate-adaptive-study .research}
Depends: #scientific-surface-ledger #integrate-fixed
Refs: 215, 222

Design adaptive quadrature with bounded evaluations, subinterval storage, explicit error estimates and nonconvergence status before choosing a parallel work scheduler.

### [ ] Special function domains {#special-function-domains}
Depends: #math-surface #math-oracles #scientific-surface-ledger
Refs: 236, 404

Organize special functions by numerical family, domain and stable scaled/logarithmic forms, choosing representative cases from NumPy and SciPy according to kernel demand instead of making any one function a mandatory gateway.

### [ ] Callable quadrature {#integrate-callback}
Depends: #callable-effects #integrate-fixed
Refs: 214, 222

Implement fixed-order batched quadrature over a typed pure callable with explicit reduction precision, checking integral x\*x on \[0,1] equals 1/3 and reversed limits change sign.

### [ ] Probability primitives {#probability-primitives .research}
Depends: #special-function-domains
Refs: 407, 236

Study stable log-density and log-CDF kernels with explicit domain boundaries and counter-based random streams, separating numerical primitives from PyMC inference and differentiation.

### [ ] Masked convolution {#science-convolution .research}
Depends: #math-oracles
Refs: 405

Define mask and NaN handling for normalized direct convolution, including zero valid weight, boundary padding and FFT crossover benchmarks.

### [ ] Irregular spectra {#science-periodogram .research}
Depends: #la-basic-gemm #la-basic-norm #la-reuse
Refs: 406

Study weighted Lomb-Scargle kernels with explicit frequency grids, normalization and conditioning, validating unevenly sampled synthetic sinusoids without promising significance estimates. Start with a bounded real weighted least-squares reference; complex or alternative decomposition paths are selected extensions, not universal prerequisites.

### [ ] Scaled special function {#lesson-4-2}
Depends: #math-oracles #special-i0 #special-i0e
Refs: 212

Publish a focused planned lesson after its APIs are admitted.

- Input: x=\[0,-1,1,1000].
- Expected: i0(0)=i0e(0)=1; both functions are even; i0e(1000) remains positive and finite; where unscaled i0 is representable, i0e(x)≈exp(-abs(x))\*i0(x). Use independent high-precision reference/error bounds rather than decimals as exact truth.
- Failure: The i0(1000) overflow path follows an explicit overflow policy; i0e must not be computed by first overflowing i0.
- Resolve before implementation: Public special-function namespace and overflow behavior are still contract work.

### [ ] Integration preserves sample order {#lesson-4-3}
Depends: #acc-family-contract #integrate-trapezoid
Refs: 213

Publish a focused planned lesson after its APIs are admitted.

- Input: x=\[0,1,3], y=\[0,1,3]; then reverse both arrays.
- Expected: Trapezoidal result is 4.5 forward and -4.5 reversed; no sorting is permitted. The same row in a batch reduces only the selected axis.
- Failure: Mismatched x/y lengths or invalid axis produce clear shape errors; empty/single sample behavior follows the declared contract.
- Resolve before implementation: Sampling axis, empty-input result and dtype/acc interpretation must be accepted.
