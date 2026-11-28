## [~] Index-string operations: `.ein()` {#ein}
Refs: ../05-profiling/bench-examples.md, callable-kernels.md, math-coverage.md

## 1. Notation

A call is `outs = einx.OP("vectorization", ins...)`. The expression is `inputs -> outputs`: tensors split by commas, axes by spaces.

## 2. The core idea

An operation plus its vectorization is the whole API. The paper's Table 2 reduces NumPy's surface to four families that are vectorized the same way: identity (permute, flatten, repeat, concatenate), scalar, reduction and dot, with indexing and "any other" as extras. Only the elementary op changes; the string is the same rule everywhere.

## 3. krn today and what the notation adds

| Need | krn today | notation adds |
|---|---|---|
| Elementwise with alignment | Tile and Tensor overloads, broadcast only as the explicit overload shapes allow | any alignment, by name |
| Reduction | `Tensor.sum(axis=None, keepdims)`; tile reductions default to `axis=-1` | several axes at once, output by name |
| Contraction | `Tile @` for 2-D f16, bf16, f8 and f32 to f32; `Tile.dot(D=, Acc=)` | batched and grouped contractions, no transposes |
| Views | `.T`, `transpose(*axes)`, `_reshape`, `copy` | one spelling for permute, flatten, broadcast |
| softmax, cumsum | host versions in `lib/tensor_scan.py`; `Tile.softmax` is `todo()` | an elementary `[...] -> [...]` |
| Block subscripts | `x.max[2, 2]()` | brackets with the same role |

## 4. Design

```python
Tensor.ein(self, expr: str, *others: Tensor | Tile, op: Elementary | None = None, **sizes: int) -> Tensor
Tile.ein(self, expr: str, *others: Tile | Tensor, op: Elementary | None = None, **sizes: int) -> Tile
krn.ein(expr: str, *operands: Tensor | Tile | np.ndarray, op: Elementary | None = None, **sizes: int) -> Tensor | Tile
```

## 5. Lowering

Parse at capture. A kernel's expression must be a string literal; capture parses it once per operand rank and shape constant and caches the frozen result. Solve lengths from operand shapes, `sizes` keywords and products for flattened groups. Classify each name: grid (output, unbracketed), argument (bracketed), contracted (dot), reduced (op), broadcast (output only).

## 6. Payoff on the eight KernelBench folders

| Problem | krn kernel body | `.ein` form | Verdict |
|---|---|---|---|
| L1_001 GEMM | 239 B, 7 lines | 261 B, 7 lines | none; `@` is shorter |
| L1_016 transposed GEMM | 239 B, 7 lines | 261 B, 7 lines | none; `.T` is already free |
| L1_023 softmax | 422 B, 14 lines | 95 B, 3 lines | large, but `x.softmax(axis=1)` already exists; the one-liner needs a full row to fit a tile |
| L1_026 GELU | 177 B, 7 lines | 191 B, 7 lines | none |
| L1_040 LayerNorm | 538 B, 16 lines | 201 B host, 4 launches | host only; one kernel needs chunked lowering |
| L1_047 sum dim 1 | 285 B, 7 lines | 286 B kernel; 63 B host | none in-kernel; host sugar over `sum(axis=1, keepdims=True)` |
| L1_088 MinGPT GELU | 251 B, 8 lines | unchanged | none |

## 7. Risks and open questions

- Errors: `EinSyntaxError`, `EinRankError`, `EinAxisError`, `EinOpError`, `EinRefusal`. Each names the operand, expected against actual, and the fix (CONTRIBUTING rule 14).
- Typing: `ty` cannot read the string. Shapes are checked at capture, return type stays `Tensor[E, *tuple[int, ...]]` as reductions do, and `...` needs a known rank, which `Tensor[T.f32, int, int, int]` gives but `*tuple[int, ...]` does not.
- Two spellings for elementwise work, `x.map(f)` and `x.ein("...", op=f)`. Rule 6 wants one. Decide before implementing.
- Error contracts differ: softmax raises on host and yields NaN on device. `ein` inherits both and must say so.
- CONTRIBUTING forbids placeholder bodies, but `tile.py` and `tensor.py` hold 115 `return todo()` bodies. Clarify the convention before adding stubs.

## Related prior art

- einsum (NumPy, Wiebe 2011): index strings for contractions, with an arrow mode; it does not vectorize other ops.
- einops (Rogozhnikov): rearrange, reduce and repeat with parenthesized flattening; a fixed op set defined by example.
- jaxtyping: symbolic shape names in annotations, checked at run time; no operations.
- Named tensors (PyTorch, Haliax): ops match axis names implicitly; no notation of their own.
- Dex (Paszke et al., 2021): typed index sets in a pointful language of its own, not embedded in Python.
- Halide: algorithm kept apart from schedule; krn's tile sizes as launch configuration make the same split.
