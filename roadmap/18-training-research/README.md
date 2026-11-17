# [ ] Training research {#m-training-research}

**From Optimizer research.** Build reusable optimizer kernels that can replace qualified pieces of existing training frameworks; verify state, failures and learning behavior before claiming a faster training step. **Research:** Can low-precision polar/SVD/QR alternatives improve Muon’s cost-quality tradeoff while preserving useful optimizer geometry?

**From Precision training.** Find the lowest useful precision per training stage under a declared quality and cost budget; distinguish native instruction support, numerical simulation and successful training, keeping fully FP4 execution a hypothesis. **Research:** How much of forward, backward and optimizer state can use FP4 at a fixed quality target, and which higher-precision islands remain necessary?

**From Adaptive storage.** Test explicit per-block precision and sparse corrections as independent representations with bounded metadata and failure handling; successful FP4 training is not a prerequisite. **Research:** When does block precision or dense-plus-sparse correction beat a uniform wider tensor in error, memory and total cost?

## Features

1. [krn.nn.optim](optimizer-state.md)
2. [Muon research](optimizer-muon.md)
3. [Framework integration](optimizer-frameworks.md)
4. [Precision experiments](training-fp4.md)
5. [Training contracts](training-recipe-contract.md)
6. [Heterogeneous storage](training-mixed-storage.md)
7. [Examples](examples-14.md)
8. [Milestone review](review-m-training-research.md)
