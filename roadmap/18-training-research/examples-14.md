## [ ] Examples {#examples-14}

### [ ] Optimizer steps {#example-14-1}
Depends: #optim-sgd #optim-adamw #optim-resume #example-case-contract #bench-qualified-envelope

### [ ] MNIST training {#example-14-2}
Depends: #training-mnist #example-case-contract #bench-qualified-envelope

### [ ] Muon comparison {#example-14-3}
Depends: #muon-newton-schulz #muon-polar-reference #example-case-contract #bench-qualified-envelope

### [ ] Per-head update {#example-14-4}
Depends: #muon-head-specialization #example-case-contract #bench-qualified-envelope

### [ ] Compiled training {#example-14-5}
Depends: #training-compile #titan-replacement #example-case-contract #bench-qualified-envelope

### [ ] Linear backward {#example-15-1}
Depends: #fp4-training-baseline #example-case-contract #bench-qualified-envelope

### [ ] Training quantizer {#example-15-2}
Depends: #fp4-transpose #fp4-stochastic #fp4-hadamard #example-case-contract #bench-qualified-envelope

### [ ] Low precision Muon {#example-15-4}
Depends: #fp4-muon #example-case-contract #bench-qualified-envelope

### [ ] Precision islands {#example-15-5}
Depends: #fp4-sensitive-stages #training-performance-ledger #example-case-contract #bench-qualified-envelope

### [ ] Combined training {#example-fp4-joint}
Depends: #fp4-sensitive-stages #fp4-recipe-parity #example-case-contract #profile-provider-admission

### [ ] Sparse precision exceptions {#example-15-3}
Depends: #mixed-capacity #mixed-algebra #example-case-contract #bench-qualified-envelope

### [ ] Typed blocks {#example-storage-blocks}
Depends: #mixed-block-storage #example-case-contract #profile-provider-admission

### [ ] Overflow replay {#example-storage-replay}
Depends: #mixed-overflow-replay #example-case-contract #profile-provider-admission

### [ ] Composite products {#example-storage-products}
Depends: #mixed-algebra #example-case-contract #profile-provider-admission

### [ ] Density crossover {#example-storage-cost}
Depends: #mixed-capacity #mixed-underflow #mixed-break-even #example-case-contract #profile-provider-admission
