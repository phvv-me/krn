## [ ] Examples {#examples-14}

### [ ] Optimizer steps {#example-14-1}
Depends: #optim-sgd #optim-adamw #optim-resume #example-case-contract #bench-qualified-envelope
Refs: 489, 491, 490

Implement tiny SGD and AdamW updates with an independent scalar oracle.

**Cases.** SGD p=\[1,-2], g=\[.25,-.5], lr=.1 without momentum or decay gives \[.975,-1.95]; AdamW p=\[1,-2], g=\[1,-1], lr=.1, decay=.1, betas=(0,0), eps=0 gives \[.89,-1.88], with moments and step checked separately, then test zero gradients using ordinary positive epsilon.

**Guide.** Publish a self-contained planned guide at [guides/optimizer-research/#example-1](https://krn.dev/guides/optimizer-research/#example-1) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness passes, compare qualified compilation, memory and execution measurements against the declared reference, reporting research quality and failed hypotheses rather than promising a speedup.

### [ ] MNIST training {#example-14-2}
Depends: #training-mnist #example-case-contract #bench-qualified-envelope
Refs: 489, 491, 492

Swap qualified SGD and AdamW kernels in the same bounded Torch MNIST model and data order.

**Cases.** Compare saved states and learning curves with the pinned optimizer under declared tolerances, include a zero-learning-rate negative control and make no fixed accuracy promise before measurement.

**Guide.** Publish a self-contained planned guide at [guides/optimizer-research/#example-2](https://krn.dev/guides/optimizer-research/#example-2) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness passes, compare qualified compilation, memory and execution measurements against the declared reference, reporting research quality and failed hypotheses rather than promising a speedup.

### [ ] Muon comparison {#example-14-3}
Depends: #muon-newton-schulz #muon-polar-reference #example-case-contract #bench-qualified-envelope
Refs: 495, 492, 231

Compare approximate Muon and an SVD-polar reference on tiny square, rectangular and rank-deficient matrices.

**Cases.** A zero orthogonalizer input, or both zero gradient and zero existing momentum, yields zero update; the partial polar reference has unit retained singular values and zero null directions, while approximate Muon follows its pinned map.

**Guide.** Publish a self-contained planned guide at [guides/optimizer-research/#example-3](https://krn.dev/guides/optimizer-research/#example-3) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness passes, compare qualified compilation, memory and execution measurements against the declared reference, reporting research quality and failed hypotheses rather than promising a speedup.

### [ ] Per-head update {#example-14-4}
Depends: #muon-head-specialization #example-case-contract #bench-qualified-envelope
Refs: 496, 497

Apply full-matrix and per-head Muon to the same tiny QKV projection.

**Cases.** Preserve head mapping and state layout and report different updates for deliberately unequal head scales as distinct algorithms rather than a parity failure.

**Guide.** Publish a self-contained planned guide at [guides/optimizer-research/#example-4](https://krn.dev/guides/optimizer-research/#example-4) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness passes, compare qualified compilation, memory and execution measurements against the declared reference, reporting research quality and failed hypotheses rather than promising a speedup.

### [ ] Compiled training {#example-14-5}
Depends: #training-compile #titan-replacement #example-case-contract #bench-qualified-envelope
Refs: 493, 498, 499, 494

Compile one framework training step and replace one TorchTitan optimizer component in a bounded fixture.

**Cases.** Eager, cached and compiled paths agree under the selected contract, save/resume preserves state, and compilation plus optimizer mutations and RNG are measured explicitly.

**Guide.** Publish a self-contained planned guide at [guides/optimizer-research/#example-5](https://krn.dev/guides/optimizer-research/#example-5) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness passes, compare qualified compilation, memory and execution measurements against the declared reference, reporting research quality and failed hypotheses rather than promising a speedup.

### [ ] Linear backward {#example-15-1}
Depends: #fp4-training-baseline #example-case-contract #bench-qualified-envelope
Refs: 500, 501, 494

Implement one small linear layer forward and both gradients with the admitted NVFP4 recipe and precision ledger.

**Build.** Implement a simplified FP4 linear forward and surrogate backward diagnostic, then qualify the full pinned recipe as a separate acceptance arm.

**Cases.** Compare Y, dX and dW against an independent higher-precision oracle including zero, ragged and saturation cases; mark unavailable native FP4 separately from emulated rounding. State the surrogate gradient formulas explicitly and attach fp4-recipe-parity before claiming reproduction of the full training recipe.

**Guide.** Publish a self-contained planned guide at [guides/precision-training/#example-1](https://krn.dev/guides/precision-training/#example-1) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness passes, compare qualified compilation, memory and execution measurements against the declared reference, reporting research quality and failed hypotheses rather than promising a speedup.

### [ ] Training quantizer {#example-15-2}
Depends: #fp4-transpose #fp4-stochastic #fp4-hadamard #example-case-contract #bench-qualified-envelope
Refs: 500, 501, 494

Exercise training transposes, block scales, stochastic rounding and matched Hadamard transforms.

**Cases.** Check reconstruction and row/column scale mapping independently, preserve seeded random streams and count all preparation costs without promising bitwise stochastic equivalence.

**Guide.** Publish a self-contained planned guide at [guides/precision-training/#example-2](https://krn.dev/guides/precision-training/#example-2) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness passes, compare qualified compilation, memory and execution measurements against the declared reference, reporting research quality and failed hypotheses rather than promising a speedup.

### [ ] Low precision Muon {#example-15-4}
Depends: #fp4-muon #example-case-contract #bench-qualified-envelope
Refs: 495, 501, 231, 492

Compare low-precision products in approximate Muon and polar-style alternatives against qualified wider baselines.

**Cases.** Record update spectra, reconstruction where applicable, trajectory and total time; different spectral maps remain named alternatives and zero or rank-deficient inputs stay covered.

**Guide.** Publish a self-contained planned guide at [guides/precision-training/#example-3](https://krn.dev/guides/precision-training/#example-3) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness passes, compare qualified compilation, memory and execution measurements against the declared reference, reporting research quality and failed hypotheses rather than promising a speedup.

### [ ] Precision islands {#example-15-5}
Depends: #fp4-sensitive-stages #training-performance-ledger #example-case-contract #bench-qualified-envelope
Refs: 500, 501, 494

Lower one stage at a time in a bounded tiny training model.

**Cases.** Expose an E2M1 fixed-reconstruction-scale-1 nearest-even rounding-stall control at parameter 1 under repeated subtraction of .01 rounded after every update without master state; report quality and time-to-target for successful mixed recipes and retain failures of the all-FP4 hypothesis.

**Guide.** Publish a self-contained planned guide at [guides/precision-training/#example-4](https://krn.dev/guides/precision-training/#example-4) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness passes, compare qualified compilation, memory and execution measurements against the declared reference, reporting research quality and failed hypotheses rather than promising a speedup.

### [ ] Combined training {#example-fp4-joint}
Depends: #fp4-sensitive-stages #fp4-recipe-parity #example-case-contract #profile-provider-admission
Refs: 501, 494, 500

Combine the admitted forward, backward and optimizer precision settings in one complete bounded training step.

**Cases.** Record the complete precision ledger and held-out quality against the wider baseline; preserve a failed combination even when every isolated stage passed.

**Guide.** Publish a self-contained planned guide at [guides/precision-training/#example-5](https://krn.dev/guides/precision-training/#example-5) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness, compare compilation, memory and total execution cost against the same declared reference using a qualified profiler and a bounded optimization budget.

### [ ] Sparse precision exceptions {#example-15-3}
Depends: #mixed-capacity #mixed-algebra #example-case-contract #bench-qualified-envelope
Refs: 473, 474, 475, 476

Run the explicit composite arithmetic fixture and materialize its result.

**Cases.** \[120,10]+\[20,2] yields \[140,12] through an i16 exception and int8 base; default arithmetic still raises, capacity exhaustion is explicit, and lost source precision is not reconstructed magically.

**Guide.** Publish a self-contained planned guide at [guides/adaptive-storage/#example-1](https://krn.dev/guides/adaptive-storage/#example-1) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness passes, compare qualified compilation, memory and execution measurements against the declared reference, reporting research quality and failed hypotheses rather than promising a speedup.

### [ ] Typed blocks {#example-storage-blocks}
Depends: #mixed-block-storage #example-case-contract #profile-provider-admission
Refs: 473, 474, 475, 476

Round-trip an explicit block-typed matrix without pretending it is a uniform-dtype array.

**Cases.** A 4x4 matrix with one f32 tile and other f16 tiles materializes the declared values and reports metadata bytes.

**Guide.** Publish a self-contained planned guide at [guides/adaptive-storage/#example-2](https://krn.dev/guides/adaptive-storage/#example-2) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness, compare compilation, memory and total execution cost against the same declared reference using a qualified profiler and a bounded optimization budget.

### [ ] Overflow replay {#example-storage-replay}
Depends: #mixed-overflow-replay #example-case-contract #profile-provider-admission
Refs: 473, 474, 475, 476

Replay a pure operation only when original operands and pre-narrowing range checks make it safe.

**Cases.** \[120,10]+\[20,2] can explicitly produce base \[0,12] plus i16 replacement 140 at index 0; ordinary checked arithmetic still raises OverflowError.

**Guide.** Publish a self-contained planned guide at [guides/adaptive-storage/#example-3](https://krn.dev/guides/adaptive-storage/#example-3) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness, compare compilation, memory and total execution cost against the same declared reference using a qualified profiler and a bounded optimization budget.

### [ ] Composite products {#example-storage-products}
Depends: #mixed-algebra #example-case-contract #profile-provider-admission
Refs: 473, 474, 475, 476

Compare a composite matrix product with its materialized reference.

**Cases.** Include base-correction and correction-correction terms when both inputs have exceptions; nonlinear maps cannot reuse linear residual rules.

**Guide.** Publish a self-contained planned guide at [guides/adaptive-storage/#example-4](https://krn.dev/guides/adaptive-storage/#example-4) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness, compare compilation, memory and total execution cost against the same declared reference using a qualified profiler and a bounded optimization budget.

### [ ] Density crossover {#example-storage-cost}
Depends: #mixed-capacity #mixed-underflow #mixed-break-even #example-case-contract #profile-provider-admission
Refs: 473, 474, 475, 476

Measure metadata and execution cost as the exceptional-value density increases.

**Cases.** Report where uniform wider storage is preferable and include capacity overflow and already-lost underflow information.

**Guide.** Publish a self-contained planned guide at [guides/adaptive-storage/#example-5](https://krn.dev/guides/adaptive-storage/#example-5) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness, compare compilation, memory and total execution cost against the same declared reference using a qualified profiler and a bounded optimization budget.
