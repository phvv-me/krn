## [ ] Examples {#examples-14}

### [ ] Optimizer steps {#example-14-1}
Depends: #optim-sgd #optim-adamw #optim-resume #example-case-contract #bench-qualified-envelope
Refs: 489, 491, 490

### [ ] MNIST training {#example-14-2}
Depends: #training-mnist #example-case-contract #bench-qualified-envelope
Refs: 489, 491, 492

### [ ] Muon comparison {#example-14-3}
Depends: #muon-newton-schulz #muon-polar-reference #example-case-contract #bench-qualified-envelope
Refs: 495, 492, 231

### [ ] Per-head update {#example-14-4}
Depends: #muon-head-specialization #example-case-contract #bench-qualified-envelope
Refs: 496, 497

### [ ] Compiled training {#example-14-5}
Depends: #training-compile #titan-replacement #example-case-contract #bench-qualified-envelope
Refs: 493, 498, 499, 494

### [ ] Linear backward {#example-15-1}
Depends: #fp4-training-baseline #example-case-contract #bench-qualified-envelope
Refs: 500, 501, 494

### [ ] Training quantizer {#example-15-2}
Depends: #fp4-transpose #fp4-stochastic #fp4-hadamard #example-case-contract #bench-qualified-envelope
Refs: 500, 501, 494

### [ ] Low precision Muon {#example-15-4}
Depends: #fp4-muon #example-case-contract #bench-qualified-envelope
Refs: 495, 501, 231, 492

### [ ] Precision islands {#example-15-5}
Depends: #fp4-sensitive-stages #training-performance-ledger #example-case-contract #bench-qualified-envelope
Refs: 500, 501, 494

### [ ] Combined training {#example-fp4-joint}
Depends: #fp4-sensitive-stages #fp4-recipe-parity #example-case-contract #profile-provider-admission
Refs: 501, 494, 500

### [ ] Sparse precision exceptions {#example-15-3}
Depends: #mixed-capacity #mixed-algebra #example-case-contract #bench-qualified-envelope
Refs: 473, 474, 475, 476

### [ ] Typed blocks {#example-storage-blocks}
Depends: #mixed-block-storage #example-case-contract #profile-provider-admission
Refs: 473, 474, 475, 476

### [ ] Overflow replay {#example-storage-replay}
Depends: #mixed-overflow-replay #example-case-contract #profile-provider-admission
Refs: 473, 474, 475, 476

### [ ] Composite products {#example-storage-products}
Depends: #mixed-algebra #example-case-contract #profile-provider-admission
Refs: 473, 474, 475, 476

### [ ] Density crossover {#example-storage-cost}
Depends: #mixed-capacity #mixed-underflow #mixed-break-even #example-case-contract #profile-provider-admission
Refs: 473, 474, 475, 476
