## [ ] Recurrent programs {#recurrent-programs}
Gate: Separate weight sharing, token recurrence, associative scan and physical kernel fusion.

### [ ] Reference {#recurrent-reference .research}
Depends: #callable-effects #scan-affine-contract
Refs: 511, 435, 512

Define separate reference programs for shared-depth recurrence, token recurrence and a true affine scan before combining them.

- Acceptance: Record the recurrence axis, state shape, causal dependencies and parameters shared by each program; do not use one-layer and one-launch interchangeably.

### [ ] Sphere {#recurrent-sphere .research}
Depends: #acc-defaults #checked-error-boundary #torch-interop-checks
Refs: 513, 518

Define exp_x(w)=cos(norm(w))\*x+sinc(norm(w))\*w for unit x and tangent w with unnormalized sinc(0)=1, keeping projection and clipping in an explicit wrapper; verify zero, unclipped quarter-turn and post-projection norm-limit-1 cases with an explicit clipping-boundary derivative convention.

```python
# Proposed reference math, not krn implementation.
# project raw u first: w = u - dot(x, u) * x
# optional clip: w *= min(1, limit / norm(w)) with zero guard
# exp_x(w) = cos(norm(w)) * x + sinc(norm(w)) * w
# x=(1,0), w=(0,pi/2), no clip -> (0,1)
# x=(1,0), u=(0,2), clip=1 -> (cos(1),sin(1))
```

### [ ] Backward {#recurrent-backward .research}
Depends: #torch-interop-checks #recurrent-reference #recurrent-sphere
Refs: 511, 505

Verify full recurrent gradients against framework autograd before adding an optimized backward.

- Acceptance: For f(w)=0.5(w³)² at w=2, the shared gradient is 96; compare recurrence depths 1,2,4, non-contiguous inputs and masked sequences.

### [ ] Accumulate {#recurrent-accumulate .research}
Depends: #optim-state-contract #muon-polar-reference #recurrent-backward
Refs: 511, 519

Accumulate every shared-use gradient before applying a nonlinear optimizer transform.

- Acceptance: With G1=diag(3,1) and G2=diag(−1,3), verify polar(G1+G2)=I while polar(G1)+polar(G2)=diag(0,2).

Combine shared-use and admitted microbatch/replica contributions with declared sum/mean semantics, unscale and check, apply prescribed clipping, then transform and update once.

### [ ] Scan {#recurrent-scan .research}
Depends: #scan-affine-contract #recurrent-reference
Refs: 435, 512

Accept scan lowering only for recurrences with a bounded associative composition and independently available coefficients.

- Acceptance: For a=(2,3), b=(1,4), x0=1, obtain states (3,13) and combined affine pair (6,7); keep x→x²+1 as a sequential reference unless an alternative algebra is proved.
