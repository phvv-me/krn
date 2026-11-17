## [ ] Shifted operators {#spectral-shifted-path}

### [ ] Matrix-free shifts {#spectral-shifted-iterative .research}
Depends: #sparse-gmres #ss-complex #spectral-hvp #spectral-memory
Refs: 70, 507

Implement a bounded complex shifted-solve adapter for HVP operators with block right-hand sides, explicit preconditioning and per-shift residuals against the original operator, refusing dense materialization and ordinary CG for a non-Hermitian complex shift.
