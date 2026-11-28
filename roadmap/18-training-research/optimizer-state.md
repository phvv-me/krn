## [ ] krn.nn.optim {#optimizer-state}
Gate: Optional framework adapters own model training; kernels expose explicit state and effects.

### [ ] Optimizer state {#optim-state-contract}
Depends: #num-ir #num-dispatch #num-opaque #num-emulator-exact #num-emulator-bulk #checked-error-boundary #torch-schema
Refs: 489, 490, 491, 492

### [ ] SGD update {#optim-sgd}
Depends: #optim-state-contract
Refs: 489

### [ ] Adam update {#optim-adam}
Depends: #optim-state-contract
Refs: 490

### [ ] AdamW update {#optim-adamw}
Depends: #optim-adam
Refs: 491, 490

### [ ] Grouped updates {#optim-group-fusion}
Depends: #bench-qualified-envelope #optim-adamw
Refs: 489, 491, 493

### [ ] Resume semantics {#optim-resume}
Depends: #optim-state-contract #optim-adamw
Refs: 491, 494
