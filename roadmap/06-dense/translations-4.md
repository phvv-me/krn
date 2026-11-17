## [ ] Translated references {#translations-4}

### [ ] Tiled matrix multiplication {#translation-gemm}
Depends: #return-allocation #layout-ir-abi #layout-cpu #layout-cuda #layout-metal #layout-bounded-slices #dot-output-contract #la-basic-gemm
Refs: 373, 65

Implement the proposed tiled matrix multiplication contract with its independent fixture before optimizing.

- Input: A=\[\[1, 2, 3], \[4, 5, 6]], B=\[\[1, 0], \[0, 1], \[1, 1]].
- Expected: Output \[\[4, 5], \[10, 11]]; the logical K=3 case exercises a partial tile.
- Validate A.shape\[1] == B.shape\[0] and output ownership before launch.
- K=0 produces the zero matrix; zero M/N produces an empty output without an invalid launch.
- Check ragged M/N/K, storage strides and accumulator precision separately from throughput.

Proposed syntax and arithmetic are not execution evidence. The synchronous bounded-slice path precedes M5 pipelining: each slice has capacity bk, valid extent stop-start and excluded tail lanes; this requires its own capture and lowering receipt.

```python
from krn import Const, Matrix, T, block, kernel, memory, struct, zeros

@struct
class Matmul:
    bm: Const[int] = 64
    bn: Const[int] = 64
    bk: Const[int] = 32

@kernel
def gemm(s: Matmul, a: Matrix[T.f16], b: Matrix[T.f16]) -> Matrix[T.f32]:
    c = memory.empty((a.shape[0], b.shape[1]), dtype=T.f32, space="global")
    rows, cols = block.tile(s.bm, s.bn)
    acc = zeros(T.f32, s.bm, s.bn)
    for start in range(0, a.shape[1], s.bk):
        stop = min(start + s.bk, a.shape[1])
        acc += a[rows, start:stop].dot(b[start:stop, cols], dtype=T.f32, acc=T.f32)
    c[rows, cols] = acc
    return c
```
