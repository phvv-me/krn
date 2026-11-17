## [ ] Research operators {#spectral-operators}
Gate: Declare the mathematical operator and its higher-order derivative support before solving.

### [ ] Subspace methods {#spectral-source-study .research}
Refs: 503, 497, 504

Audit GaLore, Dion and SOAP at pinned source revisions to distinguish gradient projection, orthogonal updates and curvature preconditioning before choosing a spectral operator.

### [ ] Higher derivatives {#spectral-higher-order}
Depends: #torch-interop-checks
Refs: 505, 506

Select forward-over-reverse or reverse-over-reverse HVP construction and qualify only its required derivative paths against a tiny quadratic, recording other JVP/VJP/double-backward combinations as separate capabilities and refusing missing support.

### [ ] Operator {#spectral-operator .research}
Depends: #torch-interop-checks #sparse-operator #spectral-source-study
Refs: 505, 507, 508

Define explicit Hessian, Gauss–Newton, covariance, layer-weight and rectangular-gradient operator adapters with dimension, dtype and symmetry metadata.

- Acceptance: Reject an eigenvalue request for an unspecified model-wide tensor collection or rectangular operator; support explicit singular-value and Gram alternatives.

### [ ] Vector products {#spectral-hvp .research}
Depends: #spectral-higher-order #spectral-operator
Refs: 505, 507

Implement a matrix-free HVP adapter that freezes the checkpoint and stochastic context and reports unsupported derivative paths.

- Acceptance: For L(theta)=0.5 thetaᵀ diag(−2,1,3) theta and v=(1,2,3), return (−2,2,9); verify linearity and symmetry within declared tolerance.
