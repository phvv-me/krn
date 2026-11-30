## [ ] krn.nn.optim {#optimizer-state}
Gate: Optional framework adapters own model training; kernels expose explicit state and effects.

### [ ] Optimizer state {#optim-state-contract}
Depends: #num-ir #num-dispatch #num-opaque #num-emulator-exact #num-emulator-bulk #checked-error-boundary #torch-schema

### [ ] SGD update {#optim-sgd}
Depends: #optim-state-contract

### [ ] Adam update {#optim-adam}
Depends: #optim-state-contract

### [ ] AdamW update {#optim-adamw}
Depends: #optim-adam

### [ ] Grouped updates {#optim-group-fusion}
Depends: #bench-qualified-envelope #optim-adamw

### [ ] Resume semantics {#optim-resume}
Depends: #optim-state-contract #optim-adamw
