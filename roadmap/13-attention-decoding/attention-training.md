## [ ] Attention training {#attention-training}
Gate: Forward qualification does not wait for autograd; backward is a separate capability with its own source and error receipts.

### [ ] Backward contract {#attention-gradient-cases}
Depends: #attention-head-contract #serve-attention-backward

### [ ] Dropout mapping {#attention-dropout}
Depends: #random-stream #attention-gradient-cases
