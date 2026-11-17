## [ ] Translated references {#decode-translations}

### [ ] Split decoding states {#translation-split-decode}
Depends: #attention-state-contract #serve-partial-attention-merge
Refs: 332, 280

Implement the proposed split decoding states contract with its independent fixture before optimizing.

- Input: Zero logits; left value state=\[2], LSE=ln(1); right value state=\[6], LSE=ln(2).
- Expected: Merged value=\[14/3], LSE=ln(3), rather than the unweighted mean 4.
- Each partial output is normalized for its own keys; LSE carries that partition’s normalization mass.
- Both states must use the same scale, mask, value space and logarithm convention; reject incompatible metadata.
- The illustration uses the accepted natural-log public convention; FlashInfer’s base-2 state needs conversion.
- Empty-state identity and nonfinite cases remain blocked on the attention contract; this restricted helper accepts finite nonempty states.

Proposed syntax and arithmetic are not execution evidence. Nonfinite support is blocked on num-softmax-nonfinite; the finite fixture is a scoped prototype, not full admission. Its mathematical fixture may be studied now; implementation dispatch waits for the normalization policy dependency.

```python
from krn import T, Vector, kernel, math

@kernel
def merge_nonempty(
    left: Vector[T.f32], left_lse: T.f32,
    right: Vector[T.f32], right_lse: T.f32,
) -> tuple[Vector[T.f32], T.f32]:
    high = max(left_lse, right_lse)
    wl = math.exp(left_lse - high)
    wr = math.exp(right_lse - high)
    total = wl + wr
    return (left * wl + right * wr) / total, high + math.log(total)
```

### [ ] Jagged attention {#translation-jagged-attention}
Depends: #return-allocation #attention-jagged-contract #serve-ragged-prefill
Refs: 281, 344

Implement the proposed jagged attention contract with its independent fixture before optimizing.

- Input: Lengths \[2, 0, 3], offsets \[0, 2, 2, 5], zero Q/K, V=\[\[2], \[4], \[6], \[8], \[10]].
- Expected: Approximately \[\[3], \[3], \[8], \[8], \[8]]; the empty document has no query rows and no output rows.
- Validate monotone offsets starting at 0 and ending at payload length, matching Q/K/V lengths and admitted integer range.
- Never read across a document boundary; repeated offsets represent an empty document, not an all-masked query.
- This baseline is noncausal self-attention with shared Q/K offsets; cross-attention and paged caches need distinct metadata.

Proposed syntax and arithmetic are not execution evidence.

```python
from krn import Matrix, T, Vector, items, kernel, memory

@kernel
def jagged_attention(
    q: Matrix[T.f32], k: Matrix[T.f32], v: Matrix[T.f32],
    offsets: Vector[T.u32], scale: T.f32,
) -> Matrix[T.f32]:
    out = memory.empty((q.shape[0], v.shape[1]), dtype=T.f32, space="global")
    for document in items(offsets.shape[0] - 1):
        begin, end = offsets[document], offsets[document + 1]
        for row in range(begin, end):
            scores = (k[begin:end, :] * q[row, :]).sum(axis=-1, keepdims=True) * scale
            weights = (scores - scores.max(axis=0, keepdims=True)).exp()
            weights = weights / weights.sum(axis=0, keepdims=True)
            out[row, :] = (weights * v[begin:end, :]).sum(axis=0)
    return out
```
