## [ ] Framework integration {#optimizer-frameworks}
Gate: Use existing Torch and MLX training machinery rather than adding an autograd or model compiler.

### [ ] MNIST integration {#training-mnist}
Depends: #research-admission #torch-interop-checks #optim-sgd #optim-adamw
Refs: 489, 491, 492

### [ ] Compiled step {#training-compile}
Depends: #specialization-budget #bench-qualified-envelope #training-mnist
Refs: 493, 498

### [ ] TorchTitan adapter {#titan-replacement}
Depends: #torch-interop-checks #optim-group-fusion #optim-resume
Refs: 499, 494

### [ ] Distributed optimizer {#titan-distributed}
Depends: #comm-lifetime #comm-transport-admission #titan-replacement
Refs: 499, 497, 494
