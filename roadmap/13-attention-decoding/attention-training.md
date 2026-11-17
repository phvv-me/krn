## [ ] Attention training {#attention-training}
Gate: Forward qualification does not wait for autograd; backward is a separate capability with its own source and error receipts.

### [ ] Backward contract {#attention-gradient-cases}
Depends: #attention-head-contract #serve-attention-backward
Refs: 343, 344, 311

Define dQ/dK/dV, broadcast-gradient reduction and saved-state ownership for each admitted exact attention variant before claiming training support.

- Check a small differentiable reference and finite differences in suitable precision, including GQA reductions and ragged segments.
- Do not apply an exact softmax derivative to quantized or selected-key forward paths without defining the intended surrogate or mathematical derivative.

### [ ] Dropout mapping {#attention-dropout}
Depends: #random-stream #attention-gradient-cases
Refs: 314, 343, 311

Specify dropout placement and logical RNG coordinates so forward and recomputation use the same mask independently of execution tiling when that invariance is requested.

- No-dropout is the first reference path; dropout backward reuses the forward logical mask rather than drawing a fresh one.
- Record deterministic backward reduction costs separately from native schedules.
