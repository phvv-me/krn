## [ ] Spectral experiments {#spectral-applications}
Gate: Budget HVPs, basis vectors and complex shifted solves; full-model dense Hessians are not the default.

### [ ] Extreme {#spectral-extreme .research}
Depends: #acc-defaults #la-qr #spectral-hvp #spectral-memory
Refs: 507, 509

Implement and compare a few-eigenpair baseline without forming the dense Hessian.

- Acceptance: Recover the known extremal eigenpairs of the diagonal fixture and report residuals, orthogonality, HVP count and basis bytes.

### [ ] Density {#spectral-density .research}
Depends: #spectral-hvp #spectral-extreme #spectral-memory
Refs: 509

Implement a spectral-density or trace estimator with error bars and a reproducible random-probe policy.

- Acceptance: Compare small-matrix estimates with exact spectra, report quadrature/probe variability and avoid claiming that a density estimate recovers every eigenpair.

### [ ] Contour {#spectral-contour .research}
Depends: #spectral-shifted-path #ss-complex #ss-filter #spectral-hvp #spectral-extreme #spectral-memory
Refs: 70, 507

Compare bounded SS/CISS with explicit contour, moments, rank and shifted tolerances; recover 1 and 3 inside the known diagonal fixture contour, reject known boundary poles or singular sampled shifts, and report unresolved boundary/completeness ambiguity rather than promising universal pole detection.

### [ ] Memory {#spectral-memory .research}
Depends: #hw-access-ledger #spectral-operator
Refs: 507, 505

Estimate memory and operation counts before launching each spectral run and stop when its declared budget cannot fit.

- Acceptance: Predict 4 GB per FP32 vector at one billion parameters and prevent accidental dense-Hessian construction; include Krylov basis and shifted workspace.

### [ ] Subspace {#spectral-subspace .research}
Depends: #research-admission #lowrank-svd #optim-state-contract #spectral-extreme #spectral-memory
Refs: 508, 490

Compare a per-layer projected optimizer with a full-space baseline including basis-refresh cost, checking full-rank gradient reconstruction and SGD equality, identity-basis Adam equality, and treating rotated-basis Adam as a changed optimizer rather than requiring parity.

### [ ] Quantization {#spectral-quantization .research}
Depends: #research-admission #quant-integer-i8 #spectral-operator
Refs: 510

Compare layerwise curvature-assisted quantization with a simple scaling baseline before using full-model Hessian spectra.

- Acceptance: On a small layer compare reconstruction error and total calibration cost and state whether the operator is a layer reconstruction Hessian or the training-loss Hessian.

### [ ] Integration {#spectral-integration .research}
Depends: #torch-interop-checks #spectral-hvp
Refs: 505, 507

Keep spectral utilities optional and consume torch/JAX differentiation where available instead of adding a second training framework.

- Acceptance: A missing derivative or incompatible callback raises a supported-operation error; no silent dense fallback or unreported framework copy.
