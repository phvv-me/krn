## [ ] Muon research {#optimizer-muon}
Gate: Approximate Muon, polar-SVD and QR alternatives are separately named algorithms.

### [ ] Muon update {#muon-newton-schulz}
Depends: #acc-defaults #la-basic-gemm #optim-state-contract
Refs: 495, 492

Port the pinned Muon momentum, normalization, rectangular orientation, quintic iteration and update scaling with its actual approximate spectral map.

- Case: Check zero momentum/gradient returns zero; compare tall and wide transposed cases, then compare singular values of the update with the pinned reference.
- Failure: Do not describe the quintic result as exactly orthogonal or assume changing coefficients/iterations preserves the optimizer.

### [ ] Muon routing {#muon-parameter-groups}
Depends: #optim-adamw #muon-newton-schulz
Refs: 495, 492

Route admitted hidden matrix parameters to Muon and embeddings, heads and scalar/vector parameters to an explicit auxiliary optimizer.

- Case: A tiny MLP uses Muon for its hidden matrix and AdamW for bias and classifier head with separately recorded learning rates.
- Failure: Refuse accidental scalar Muon parameters and duplicate/tied parameter ownership.

### [ ] Per-head Muon {#muon-head-specialization}
Depends: #layout-ir-abi #muon-parameter-groups
Refs: 496, 497

Implement an explicit per-head Q/K/V view specialization and record how momentum and learning-rate scaling differ from a full projection update.

- Case: Two synthetic attention heads with strongly different gradient magnitudes are orthogonalized independently; compare against coupled full-matrix Muon as a different algorithm.
- Failure: Incorrect head layout or fused-QKV split must fail admission; per-head and full-matrix results need not match.

Qualify the selected layout/backend only; require other target receipts before advertising portability.

### [ ] Polar reference {#muon-polar-reference}
Depends: #muon-newton-schulz
Refs: 495, 231

Implement a high-precision thin-SVD polar reference for full-rank matrices and an explicit rank-deficient/zero continuation convention before comparing it with Muon's approximate update.

- Case: For diag(3,1), the polar factor is I; for \[\[1,1],\[0,1]], it is \[\[2,1],\[-1,2]]/sqrt(5).
- Failure: Blind full U@Vh on a zero matrix can create a nonzero update; reject or define rank handling instead of treating arbitrary SVD null-space factors as meaningful.

Use a pinned Torch or LAPACK SVD oracle before krn-native SVD, define the partial polar U_r @ Vh_r with an explicit rank threshold and zero null directions, and test a zero orthogonalizer input rather than assuming a zero initial momentum buffer implies a zero step.

### [ ] Factorization variants {#muon-factor-ablation .research}
Depends: #research-admission #bench-qualified-envelope #la-basic-lu #qr-portable #muon-polar-reference
Refs: 495, 492, 231, 497

Compare polar-SVD, QR-derived, approximate Newton-Schulz and any LU-assisted proposal as separately named update algorithms, measuring update geometry and learning behavior as well as kernel time.

- Case: The shear matrix \[\[1,1],\[0,1]] has Q=I under the positive-diagonal QR convention, which differs from its polar factor; LU alone is not an orthogonalization.
- Failure: A faster factorization or smaller orthogonality residual does not prove a better optimizer; preserve equal training budgets and hyperparameter tuning rules.
