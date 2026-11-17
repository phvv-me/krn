## [ ] Framework integration {#optimizer-frameworks}
Gate: Use existing Torch and MLX training machinery rather than adding an autograd or model compiler.

### [ ] MNIST integration {#training-mnist}
Depends: #research-admission #torch-interop-checks #optim-sgd #optim-adamw
Refs: 489, 491, 492

Build a bounded PyTorch MNIST training guide that swaps only the qualified optimizer kernel while keeping model, loss, data order and autograd in Torch.

- Case: Start with an independent one-step fixture, then a fixed tiny MLP campaign comparing SGD and AdamW; add Muon with auxiliary groups only after its own acceptance.
- Failure: Do not demand monotonically decreasing minibatch loss or claim MNIST validates LLM convergence; record seed spread, sample budget and checkpoint restart.

### [ ] Compiled step {#training-compile}
Depends: #specialization-budget #bench-qualified-envelope #training-mnist
Refs: 493, 498

Compare eager, kernel-cached and framework-compiled training steps while making model, optimizer and RNG state explicit and measuring first-call and repeated-call costs separately.

- Case: Torch compiles an optimizer step; MLX's reference captures model.state, optimizer.state and random.state when dropout is used.
- Failure: Do not recreate an autograd or model graph engine; shape-dependent Python control flow must not be frozen unsafely by shapeless compilation.

### [ ] TorchTitan adapter {#titan-replacement}
Depends: #torch-interop-checks #optim-group-fusion #optim-resume
Refs: 499, 494

Use a pinned TorchTitan component override to replace one optimizer or quantization kernel and preserve checkpointing, mixed-state dtypes and declared sharding layouts.

- Case: Begin with a single-device debug model and compare one update, saved state and short loss trace before any distributed qualification.
- Failure: The historical components/optimizer.py path is stale at the inspected revision; current components/optim and typed overrides must be reverified before implementation.

### [ ] Distributed optimizer {#titan-distributed}
Depends: #comm-lifetime #comm-transport-admission #titan-replacement
Refs: 499, 497, 494

Qualify the selected optimizer against TorchTitan FlexShard or DTensor layouts, including full-matrix, per-head and block-aligned quantization requirements.

- Case: A two-rank synthetic matrix update reconstructs the specified reference while records separate redistribution, communication and local matrix work.
- Failure: Do not independently normalize arbitrary shards when the algorithm requires a full matrix or head block; absent hardware remains unverified.

Begin with qualified distributed AdamW; add per-head Muon only when its own grouping contract passes. Require execution receipts for the selected Torch process group and actual shard layout; a host mock is not a DTensor/FlexShard qualification.
