## [ ] Hybrid recurrence {#recurrent-hybrid-models}
Gate: A focused research branch combines qualified components without blocking the simple recurrent baseline.

### [ ] Hybrid reference {#recurrent-hybrid-reference .research}
Depends: #attention-reference-cases #ssm-mamba2-reference #recurrent-reference #recurrent-causality
Refs: 511, 435, 512, 437, 438, 314, 343, 332

Define a tiny causal reference combining attention, selective state-space recurrence and repeated use of one shared block, making the operation order, residuals, normalization and separate depth/token state explicit.

- Case: start with batch=1, sequence=8, width=16 and two shared-depth iterations; compare a plain framework program with the same krn operators at FP32 before low-precision or fused variants.
- Check: full-prefix and incremental outputs agree within the declared tolerance, future-token changes cannot affect earlier outputs, and each depth owns its activation/KV/recurrent state even when weights are shared.
- Research: attention/SSM ordering and normalization are named ablations, not an assumed successful single-layer LLM architecture.

```python
# Algorithm sketch; attention and ssm are reference operations.
# Parameters are shared across depth; state is not.
def block(x, kv, state, weights):
    y, kv = attention(x, kv, weights.attention)
    z, state = ssm(x + y, state, weights.ssm)
    return x + y + z, kv, state
```

### [ ] Hybrid ablations {#recurrent-hybrid-ablation .research}
Depends: #research-admission #recurrent-backward #recurrent-fusion #recurrent-training #recurrent-hybrid-reference
Refs: 511, 435, 512, 437, 438, 314, 343, 332

Compare attention-only, state-space-only and hybrid shared-block models under separately matched parameter, compute and wall-clock budgets, qualifying unfused forward/backward before measuring valid fusion boundaries.

- Report: quality, shared-parameter gradient agreement, compile/edit latency, launch count, registers/spills, state memory and time to target quality including failed trials.
- Stop: retain a negative result when fusion costs more or the architecture loses quality; one shared block does not imply one launch, an associative scan or billion-parameter viability.
- Progression: add low-precision, checkpoint and paged-cache variants only after their separate contracts pass.

Use an explicit causal next-token objective with pinned tokenization, disjoint training/evaluation sequences, held-out cross entropy and tokens per second; a deterministic synthetic fixture establishes parity before a bounded licensed-corpus pilot.
