## [ ] Translated references {#translations-11}
Gate: Code is a proposed contract; independent fixture checks do not establish compilation or hardware execution.

### [ ] Online attention {#translation-online-attention}
Depends: #attention-fa12 #attention-reference-cases
Refs: 343, 311

Implement the proposed online attention contract with its independent fixture before optimizing.

- Input: Q=\[\[0, 0]], K=\[\[0, 0], \[0, 0], \[0, 0]], V=\[\[2], \[4], \[8]], scale=1.
- Expected: Output approximately \[\[14/3]], whether keys are processed together or in valid partitions.
- This first reference is finite, nonempty, noncausal, unbatched forward attention with no dropout.
- Check normalization rescaling across key tiles and ragged key/query tails; inactive lanes contribute neither maxima, weights nor values.
- Compare to a dense higher-precision reference; native schedules need tolerance-based comparison unless stronger guarantees are requested.
- Empty/all-masked rows and nonfinite logits require their separate contracts; this reference does not decide them.

Proposed syntax and arithmetic are not execution evidence. Nonfinite support is blocked on num-softmax-nonfinite; the finite fixture is a scoped prototype, not full admission. Its mathematical fixture may be studied now; implementation dispatch waits for the normalization policy dependency.

```python
import math
from krn import Const, Matrix, T, block, full, kernel, memory, pipelined, struct, zeros

@struct
class Attention:
    queries: Const[int] = 16
    keys: Const[int] = 32

@kernel
def attention(s: Attention, q: Matrix[T.f32], k: Matrix[T.f32],
              v: Matrix[T.f32], scale: T.f32) -> Matrix[T.f32]:
    out = memory.empty((q.shape[0], v.shape[1]), dtype=T.f32, space="global")
    rows = block.tile(s.queries)
    high = full(T.f32, -math.inf, s.queries, 1)
    total = zeros(T.f32, s.queries, 1)
    acc = zeros(T.f32, s.queries, v.shape[1])
    for keys in pipelined(k.shape[0], s.keys):
        scores = (q[rows, :] @ k[keys, :].transpose()) * scale
        next_high = high.maximum(scores.max(keepdims=True))
        correction = (high - next_high).exp()
        weights = (scores - next_high).exp()
        total = total * correction + weights.sum(keepdims=True)
        acc = acc * correction + weights @ v[keys, :]
        high = next_high
    out[rows, :] = acc / total
    return out
```

### [ ] Flexible attention {#translation-flexible-attention .contract}
Depends: #specialization-combine #attention-callback-cases
Refs: 384, 385

Implement flexible attention using ordinary named calls with automatic specialization and caching.

- Input: One batch/head, zero Q/K, V=\[2,6,100], bias=\[0,ln(3),0], documents=\[4,4,9].
- Expected: Approximately \[5,5,100]; the third document cannot leak into the first two rows.
- Changing bias values reuses code; changing documents requires rebuilding or validating sparse mask metadata.
- A final all-false mask raises ZeroDivisionError; a first empty tile with later valid keys succeeds.
- Reject callback writes, allocation and group collectives; masked or padded positions must not evaluate the score callback.
- Forward admission does not establish gradients for captured buffers or deterministic backward.

```python
from krn import T, Vector, kernel, lib

def attention_with_bias(q, k, v, bias: Vector[T.f32], documents: Vector[T.u32]):
    @kernel
    def score_mod(score: T.f32, b: int, h: int, q: int, k: int) -> T.f32:
        return score + bias[k]

    @kernel
    def mask_mod(b: int, h: int, q: int, k: int) -> bool:
        return documents[q] == documents[k]

    return lib.attention(q, k, v, score_mod=score_mod, mask_mod=mask_mod)
```
