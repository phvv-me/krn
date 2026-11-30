## [ ] Framework integration {#optimizer-frameworks}
Gate: Use existing Torch and MLX training machinery rather than adding an autograd or model compiler.

### [ ] MNIST integration {#training-mnist}
Depends: #research-admission #torch-interop-checks #optim-sgd #optim-adamw

### [ ] Compiled step {#training-compile}
Depends: #specialization-budget #bench-qualified-envelope #training-mnist

### [ ] TorchTitan adapter {#titan-replacement}
Depends: #torch-interop-checks #optim-group-fusion #optim-resume

### [ ] Distributed optimizer {#titan-distributed}
Depends: #comm-lifetime #comm-transport-admission #titan-replacement
