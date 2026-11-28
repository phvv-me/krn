## [ ] Attention training {#attention-training}
Gate: Forward qualification does not wait for autograd; backward is a separate capability with its own source and error receipts.

### [ ] Backward contract {#attention-gradient-cases}
Depends: #attention-head-contract #serve-attention-backward
Refs: 343, 344, 311

### [ ] Dropout mapping {#attention-dropout}
Depends: #random-stream #attention-gradient-cases
Refs: 314, 343, 311
