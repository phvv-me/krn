## [ ] Translated references {#science-translations}

### [ ] Callable quadrature {#translation-callable-quadrature .contract}
Depends: #callable-effects #integrate-callback
Refs: 214

Implement the proposed callable quadrature contract with its independent fixture before optimizing.

- Input: Two Gauss nodes \[-1/sqrt(3),1/sqrt(3)], weights \[1,1], lo=0, hi=1, fn=square.
- Expected: Approximately 1/3; exchanging lo and hi yields approximately -1/3.
- Check equal bounds, mismatched node/weight shapes and a callback domain error.
- Node/weight construction and error estimates are separate from this integration kernel.
- This fixed rule has no adaptive convergence guarantee; f32 error must be measured against an independent high-precision integral.

Proposed syntax and arithmetic are not execution evidence.

```python
from krn import Kernel, T, Vector, kernel

@kernel
def square(x: T.f32) -> T.f32:
    return x * x

@kernel
def integrate(
    nodes: Vector[T.f32], weights: Vector[T.f32],
    lo: T.f32, hi: T.f32, fn: Kernel[[T.f32], T.f32],
) -> T.f32:
    half = (hi - lo) / 2
    points = (hi + lo) / 2 + half * nodes
    return half * (points.map(fn) * weights).sum(dtype=T.f32, acc=T.f32)
```
