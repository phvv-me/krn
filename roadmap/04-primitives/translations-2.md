## [~] Translated references {#translations-2}
Gate: Code is a proposed contract; independent fixture checks do not establish compilation or hardware execution.

### [x] Row softmax {#translation-softmax}
Depends: #num-config-portable #return-allocation #reduce-native
Refs: 369

Implement the proposed row softmax contract with its independent fixture before optimizing.

- Input: Rows \[\[0, 0, 0], \[1000, 1000, 1000]].
- Expected: Each row is approximately \[1/3, 1/3, 1/3], with row sum approximately 1.
- Test finite negative values, a ragged row width and shifts by a large common constant.
- This fixture requires nonempty finite rows; empty and nonfinite-row behavior must follow the separate numerical contract before admission.
- Do not inherit fast approximate exp merely because the upstream tutorial uses it.

Proposed syntax and arithmetic are not execution evidence. Nonfinite support is blocked on num-softmax-nonfinite; the finite fixture is a scoped prototype, not full admission.

```python
from krn import Matrix, T, items, kernel, memory

@kernel
def softmax_rows(x: Matrix[T.f32]) -> Matrix[T.f32]:
    y = memory.empty(x.shape, dtype=T.f32, space="global")
    for row in items(x.shape[0]):
        values = x[row, :]
        weights = (values - values.max()).exp()
        y[row, :] = weights / weights.sum(dtype=T.f32, acc=T.f32)
    return y
```

### [~] Layer normalization {#translation-normalization}
Depends: #num-zero #return-allocation #error-handlers #reduce-native
Refs: 263

Implement the proposed layer normalization contract with its independent fixture before optimizing.

- Input: x=\[\[1, 3]], weight=\[2, 2], bias=\[1, 1], eps=3.
- Expected: Output \[\[0, 2]].
- Use population variance; constant rows produce bias when epsilon is positive.
- An empty row follows the accepted mean ZeroDivisionError contract; failed returned storage is invalid.
- Check weight/bias dimensions and high-offset inputs where cancellation changes error.

Proposed syntax and arithmetic are not execution evidence.

```python
from krn import Matrix, T, Vector, items, kernel, memory

@kernel
def layer_norm(
    x: Matrix[T.f32], weight: Vector[T.f32], bias: Vector[T.f32], eps: T.f32
) -> Matrix[T.f32]:
    if eps <= 0:
        raise ValueError("this example requires positive epsilon")
    y = memory.empty(x.shape, dtype=T.f32, space="global")
    for row in items(x.shape[0]):
        values = x[row, :]
        centered = values - values.mean(dtype=T.f32, acc=T.f32)
        variance = (centered * centered).mean(dtype=T.f32, acc=T.f32)
        y[row, :] = centered / (variance + eps).sqrt() * weight + bias
    return y
```

### [~] Transpose and layout {#translation-transpose}
Depends: #return-allocation #layout-ir-abi #layout-cpu #layout-cuda #layout-metal
Refs: 150, 64

Implement the proposed transpose and layout contract with its independent fixture before optimizing.

- Input: x=\[\[0, 1, 2], \[3, 4, 5]].
- Expected: New contiguous output \[\[0, 3], \[1, 4], \[2, 5]].
- Distinguish an aliasing transpose view from this materialized copy.
- Check odd dimensions, admitted noncontiguous inputs and writes through independent output storage.
- Reject unsupported strides or overlapping writes rather than pretending every layout is supported.

Proposed syntax and arithmetic are not execution evidence.

```python
from krn import Matrix, T, kernel

@kernel
def transpose_copy(x: Matrix[T.f32]) -> Matrix[T.f32]:
    return x.transpose().copy()
```

### [~] Named specialization {#translation-named-specialization .contract}
Depends: #return-allocation #callable-cases #specialization-scenarios
Refs: 387, 386

Implement named specialization using ordinary named calls with automatic specialization and caching.

- Input: transform(\[2, 3], fn=square, passes=2); then transform(\[4, 5], fn=square, passes=2) with compatible metadata.
- Expected: \[16, 81], then \[256, 625], reusing compatible code while reading new values.
- Reject missing fn, unknown keyword names, duplicate binding and negative constant passes.
- passes=0 returns a new unchanged-value array; require a nonnegative passes contract for this template.
- A different callback changes code identity; ordinary x contents do not. Compile concurrently requested identical keys once.

```python
from krn import Const, Kernel, T, Vector, items, kernel, memory, static_assert

@kernel
def square(v: T.f32) -> T.f32:
    return v * v

@kernel
def transform(
    x: Vector[T.f32], *, fn: Kernel[[T.f32], T.f32], passes: Const[int] = 1,
) -> Vector[T.f32]:
    static_assert(passes >= 0, "passes must be nonnegative")
    y = memory.empty(x.shape, dtype=T.f32, space="global")
    for i in items(x.shape[0]):
        value = x[i]
        for _ in range(passes):
            value = fn(value)
        y[i] = value
    return y

# Call directly: transform(x, fn=square, passes=2).
# Compatible later calls reuse the compiler-managed specialization.
```
