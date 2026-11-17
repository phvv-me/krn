## [ ] Examples {#examples-16}

### [ ] Quadratic HVP {#example-16-1}
Depends: #spectral-hvp #example-case-contract #bench-qualified-envelope
Refs: 505

Publish a small operator guide returning H(1,2,3)=(−2,2,9) for the diagonal quadratic.

**Cases.** For L(theta)=0.5 thetaᵀ diag(−2,1,3) theta and v=(1,2,3), return (−2,2,9); verify linearity and symmetry within declared tolerance.

**Guide.** Publish a self-contained planned guide at [guides/spectral-learning/#example-1](https://krn.dev/guides/spectral-learning/#example-1) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness passes, compare qualified compilation, memory and execution measurements against the declared reference, reporting research quality and failed hypotheses rather than promising a speedup.

### [ ] Extreme eigenpairs {#example-16-2}
Depends: #spectral-extreme #example-case-contract #bench-qualified-envelope
Refs: 507

Recover eigenvalues −2 and 3 with explicit residual and memory output.

**Cases.** Recover the known extremal eigenpairs of the diagonal fixture and report residuals, orthogonality, HVP count and basis bytes.

**Guide.** Publish a self-contained planned guide at [guides/spectral-learning/#example-2](https://krn.dev/guides/spectral-learning/#example-2) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness passes, compare qualified compilation, memory and execution measurements against the declared reference, reporting research quality and failed hypotheses rather than promising a speedup.

### [ ] Contour selection {#example-16-3}
Depends: #spectral-contour #example-case-contract #bench-qualified-envelope
Refs: 70

Recover 1 and 3 inside the prescribed contour and demonstrate a boundary failure.

**Cases.** For diag(-2,1,3), center 2 and radius 1.5 select 1 and 3; a known boundary pole or singular sampled shift refuses or is explicitly moved, while unknown boundary separation remains an uncertainty and all shifted residuals are reported.

**Guide.** Publish a self-contained planned guide at [guides/spectral-learning/#example-3](https://krn.dev/guides/spectral-learning/#example-3) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness passes, compare qualified compilation, memory and execution measurements against the declared reference, reporting research quality and failed hypotheses rather than promising a speedup.

### [ ] Gradient projection {#example-16-4}
Depends: #spectral-subspace #example-case-contract #bench-qualified-envelope
Refs: 508

Show exact full-rank recovery and the measured tradeoff of a rank-limited update.

**Build.** Demonstrate full-rank gradient reconstruction and SGD equality, then compare coordinate-dependent adaptive updates and rank-limited learning separately.

**Cases.** At full orthogonal rank recover the gradient and SGD update; Adam matches only with identity bases and identical state, while a rotated first-step Adam direction for g=(2,1) can be (sqrt(2),0) instead of (1,1), with epsilon=0 and nonzero components as a deliberate arithmetic fixture.

**Guide.** Publish a self-contained planned guide at [guides/spectral-learning/#example-4](https://krn.dev/guides/spectral-learning/#example-4) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness passes, compare qualified compilation, memory and execution measurements against the declared reference, reporting research quality and failed hypotheses rather than promising a speedup.

### [ ] Curvature quantization {#example-16-5}
Depends: #spectral-quantization #example-case-contract #bench-qualified-envelope
Refs: 510

Compare small-layer calibration error and time with and without curvature information.

**Cases.** On a small layer compare reconstruction error and total calibration cost and state whether the operator is a layer reconstruction Hessian or the training-loss Hessian.

**Guide.** Publish a self-contained planned guide at [guides/spectral-learning/#example-5](https://krn.dev/guides/spectral-learning/#example-5) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness passes, compare qualified compilation, memory and execution measurements against the declared reference, reporting research quality and failed hypotheses rather than promising a speedup.

### [ ] Shared depth {#example-17-1}
Depends: #recurrent-reference #recurrent-backward #example-case-contract #bench-qualified-envelope
Refs: 511, 505

Show a repeated callable with explicit shared parameters and the scalar gradient result 96.

**Cases.** Record the recurrence axis, state shape, causal dependencies and parameters shared by each program; do not use one-layer and one-launch interchangeably. For f(w)=0.5(w³)² at w=2, the shared gradient is 96; compare recurrence depths 1,2,4, non-contiguous inputs and masked sequences.

**Guide.** Publish a self-contained planned guide at [guides/shared-block-models/#example-1](https://krn.dev/guides/shared-block-models/#example-1) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness passes, compare qualified compilation, memory and execution measurements against the declared reference, reporting research quality and failed hypotheses rather than promising a speedup.

### [ ] Scan boundary {#example-17-2}
Depends: #recurrent-scan #example-case-contract #bench-qualified-envelope
Refs: 435, 512

Compare affine scan states (3,13) with the sequential nonlinear states (2,5) and explain why only the first has the declared scan lowering.

**Cases.** For a=(2,3), b=(1,4), x0=1, obtain states (3,13) and combined affine pair (6,7); keep x→x²+1 as a sequential reference unless an alternative algebra is proved.

**Guide.** Publish a self-contained planned guide at [guides/shared-block-models/#example-2](https://krn.dev/guides/shared-block-models/#example-2) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness passes, compare qualified compilation, memory and execution measurements against the declared reference, reporting research quality and failed hypotheses rather than promising a speedup.

### [ ] Spherical step {#example-17-3}
Depends: #recurrent-sphere #recurrent-backward #example-case-contract #bench-qualified-envelope
Refs: 513, 518

Show zero-angle, clipped and quarter-turn results plus gradient and norm-drift checks.

**Cases.** With x=(1,0), tangent w=0 returns x and w=(0,pi/2) without clipping returns (0,1); projecting raw u=(0,2) then clipping to norm 1 returns (cos(1),sin(1)), with derivatives checked away from the clipping kink and the selected boundary policy tested separately.

**Guide.** Publish a self-contained planned guide at [guides/shared-block-models/#example-3](https://krn.dev/guides/shared-block-models/#example-3) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness passes, compare qualified compilation, memory and execution measurements against the declared reference, reporting research quality and failed hypotheses rather than promising a speedup.

### [ ] Causal cache {#example-17-4}
Depends: #recurrent-causality #example-case-contract #bench-qualified-envelope
Refs: 511, 435

Demonstrate incremental decoding equality and an explicit stale or wrong-depth cache failure.

**Cases.** Perturb future tokens and verify unchanged earlier outputs; compare full-prefix and incremental decoding; reject stale cache versions and distinguish local/global depth phases.

**Guide.** Publish a self-contained planned guide at [guides/shared-block-models/#example-4](https://krn.dev/guides/shared-block-models/#example-4) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness passes, compare qualified compilation, memory and execution measurements against the declared reference, reporting research quality and failed hypotheses rather than promising a speedup.

### [ ] Tiny recurrent training {#example-17-5}
Depends: #recurrent-training #example-case-contract #bench-qualified-envelope
Refs: 511, 514

Train a bounded toy model with store and checkpoint variants and publish quality, memory and total-time outputs without a scalability claim.

**Cases.** Measure time to target quality including compilation and failed runs, report seeds and intervals, and separate small pilot evidence from any scale claim.

**Guide.** Publish a self-contained planned guide at [guides/shared-block-models/#example-5](https://krn.dev/guides/shared-block-models/#example-5) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness passes, compare qualified compilation, memory and execution measurements against the declared reference, reporting research quality and failed hypotheses rather than promising a speedup.
