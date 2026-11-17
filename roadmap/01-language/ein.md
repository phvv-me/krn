## [~] Index-string operations: `.ein()` {#ein}
Refs: ../05-profiling/bench-examples.md, callable-kernels.md, math-coverage.md

Owner idea, 2026-11-11: study einx and add a `.ein()` method that can do all of that. The study below (einx, arXiv 2607.27987 and github.com/fferflo/einx, MIT; our parser and solver are written from the paper, no code is copied) is kept whole; the decision summary comes first.

**Decision summary.**
- Build `Tensor.ein`, `Tile.ein` and `krn.ein(expr, *operands, op=...)` over one small op table (about ten entries: sum, mean, max, min, softmax, cumsum, dot, subtract, multiply, gelu), not einx's 43 entry points. The expression is a string literal parsed at capture and cached by expression, shapes and dtypes. Bracketed axes go to the elementary op, unbracketed axes are the loop.
- The payoff on the eight KernelBench folders is small where krn already has the call (GEMM, GELU, sum, softmax and cumsum one-liners) and large where it does not: layer norm over trailing axes, multi-head attention, grouped contractions, reshape-heavy code (`"b h w c -> b c h w"` is a view). So it enters as the way to write those, and `#bench-examples` measures it on LayerNorm (L1_040) first.
- Decided (owner, 2026-11-11: "Keeping map and ein is fine"): elementwise work keeps both spellings, `x.map(f)` inside kernels and `x.ein("...", op=f)` where alignment or a reduction is named; CONTRIBUTING rule 6 is read as allowing them because they answer different needs (a function over elements against an index-string over axes). Each states in its docstring when to prefer the other.
- Order: slice 1 (parser, solver, identity, single-group reductions, 2-D contraction, lowering to existing ops), slice 2 (host route over `krn.lib`), slice 3 (batched dot over the grid, tile transpose and softmax, chunked long-axis reductions, fusion), slice 4 (concatenation, gather and scatter).

Built, 2026-11-13 (lane lang; second reader and card proof pending, so the item stays open): the host route of `Tensor.ein` on apple_m4 and neon. One parse per expression (cached), axis lengths solved from the operands, identities and flattened groups as views (a copy with a warning when the strides cannot express the group; a non-representable rank-4 flatten is an `EinError` that names the two-step way out), one reduction (`"sum"`, `"mean"`, `"max"`, `"min"` as strings, a Literal type) over the bracketed axes through `lib.tensor_reduce`, and a two-input matrix product through `lib.matmul`. Every other form is refused by name with the form to write. One public error class, `EinError(ValueError)`, exported from `krn.errors` (one path, rule 6, replaces the five classes below). Evidence: `tests/integration/test_ein.py` (20 cases on every device against NumPy einsum) and `examples/working/198_language_name_axes_with_ein.py`. Not built: in-kernel `Tile.ein` (next, as slice 2 once its Tile transpose is admitted), the free function `krn.ein`, binary ops, batched contraction, digits, ellipses, split groups, the shape-keyed cache (waits for a measured warm host time). Next proof: `test_ein.py` and example 198 on silo and pedro-cvlab.

Built later the same day (lane lang; second reader pending): in-kernel `Tile.ein` for the canonical product `m k, k n -> m n` and for the other orientations through `Tile.transpose` (`k m, k n -> m n`, `m k, k n -> n m`), in-kernel tile reductions (`a [b] -> a` with sum, mean, max or min over one bracketed axis of a rank-2 tile), and in-kernel elementwise add, subtract and multiply of two tiles with named axes aligned by a tile transpose (a broadcast or dropped axis is refused by name by the shared notation check); host `krn.ein` over tensors for the forms the host route supports, with subtract and multiply by name (broadcast refused by name). Evidence: `tests/integration/test_tile_ein.py`, `test_tile_elementwise_ein.py` and `test_ein.py` on apple_m4 and neon; examples 185 (tile row reductions), 187 (host elementwise) and 540 (a tiled GEMM K loop with `@` and `ein` side by side). Not built: batched contraction over the grid (`b m k, b k n -> b m n` needs the rank-3 notation and a grid axis for the batch; rank-1 and rank-3 tiles are refused by name), `Tile.transpose` and softmax registered as ein forms, digits, ellipses, split groups, concatenation, gather and scatter (slice 4), the shape-keyed cache. Next proof: the NVIDIA rows of the three tile ein files on silo and pedro-cvlab.

Batched contraction, host level, built the same day (lane lang): `krn.ein("b m k, b k n -> b m n", x, y)` on rank-3 float32 device tensors runs one library kernel (`_batched_matmul` in `lib/tensor_ein.py`) launched with `Blocks(ceil(n/16), ceil(m/16), b)`: block z is the batch (it reads `block.index().z`), blocks x and y tile each 16 by 16 product, with a pipelined K loop; the library chooses the geometry, a hand-written kernel that batches over z passes `Blocks(..., z=batch)` and reads `block.index().z` so the launch-time unused-axis check passes. The solver refuses by name a batch that does not lead both inputs, a contracted axis in the other position, an output that is not `b m n`, and brackets. Evidence: `tests/integration/test_batched_ein.py` (ragged 3 by 20 by 24 times 3 by 24 by 17 against NumPy einsum, and four refusals, apple_m4 and neon) and example 545. Not built: the in-kernel three-name form (rank-3 tiles are refused by name), dtypes other than float32, tile sizes other than 16 by 16. Next proof: `test_batched_ein.py` on silo and pedro-cvlab.


Sources: arXiv 2607.27987 (Fervers et al., "It's All Just Vectorization: einx, a Universal Notation for Tensor Operations", ICLR 2026), and fferflo/einx at HEAD (MIT, read through `gh api`: `einx/_src/frontend/ops.py`, `api.py`, `errors.py`, `namedtensor/stage1/parse.py`, `tree.py`, README and docs). krn facts come from `/Users/pedro/Developer/projects/krn/krn.py`. Size numbers are byte counts after stripping comments and indentation, a proxy for the CONTRIBUTING tokenizer metric.

State, 2026-11-13: built: `Tensor.ein` on the host, `Tile.ein` in kernels, `krn.ein` and the batched contraction (see the Built note in this file; example 198).

## 1. Notation

A call is `outs = einx.OP("vectorization", ins...)`. The expression is `inputs -> outputs`: tensors split by commas, axes by spaces.

```
expr    := tensor ("," tensor)* ["->" tensor ("," tensor)*]
tensor  := term*
term    := atom "..."?                 "..." expands to the rank-determined axes
atom    := name | digits | "[" term* "]" | "(" term* ")" | "(" term ("+" term)+ ")"
name    := [a-zA-Z_][a-zA-Z0-9_]*      digits := [0-9]+   (a fixed-length axis)
```

Semantics, read as a loop: `z[a, :, b] = OP(x[:, :, a], y[b])` is `"[cd] a, b -> a [e] b"`.

- Brackets mark the axes the elementary op receives. Unbracketed axes are the loop. An axis name is bracketed everywhere or nowhere; mixing is an error.
- A repeated name means equal lengths across operands.
- `(a b)` flattens row-major. `(a+b)` concatenates, but only in `einx.id`.
- `...` after an axis or group expands to the rank-determined number of axes, and each copy gets a counter. A bare `...` introduces a fresh name.
- A digit is an anonymous axis of that length. A scalar operand is an empty term, as in `"qk,bqkh,"`.
- Implicit output: a reduction drops its bracketed axes; `dot` brackets every input axis the output omits; an elementwise op keeps the union of inputs; a `[...] -> [...]` op returns its input's shape.

Entry points (`ops.py`, 43 public functions):
- Reductions `[...] -> []`: sum, mean, var, std, prod, max, min, logsumexp, any, all, count_nonzero.
- `dot` `[a],[a] -> []`: contraction; a flattened axis may carry the bracket.
- Binary elementwise: add, subtract, multiply, divide, true_divide, floor_divide, maximum, minimum, logaddexp, logical_and, logical_or, where, and six comparisons.
- `[...] -> [...]`: softmax, log_softmax, sort, argsort, flip, roll.
- Indexing: get_at, set_at, add_at, subtract_at, argmax, argmin.
- Identity: `id`, which permutes, flattens, broadcasts, splits and concatenates.

There is no unary math, no scan and no layer norm. A user function comes in through an adapter such as `einx.torch.adapt_with_vmap`. Keepdims is deprecated; einx writes it as a flattened `a ([b])`. Errors are named classes with a caret under the expression: SyntaxError, RankError, AxisSizeError, SemanticError, OperationNotSupportedError.

## 2. The core idea

An operation plus its vectorization is the whole API. The paper's Table 2 reduces NumPy's surface to four families that are vectorized the same way: identity (permute, flatten, repeat, concatenate), scalar, reduction and dot, with indexing and "any other" as extras. Only the elementary op changes; the string is the same rule everywhere.

The compiler parses each operand to an AST, expands ellipses and solves axis lengths from a system of equations, traces the op through the framework into a graph, prunes redundant reshapes and transposes, and `exec`s the result. `graph=True` prints that code. After the first call the cost is a cache lookup.

## 3. krn today and what the notation adds

| Need | krn today | notation adds |
|---|---|---|
| Elementwise with alignment | Tile and Tensor overloads, broadcast only as the explicit overload shapes allow | any alignment, by name |
| Reduction | `Tensor.sum(axis=None, keepdims)`; tile reductions default to `axis=-1` | several axes at once, output by name |
| Contraction | `Tile @` for 2-D f16, bf16, f8 and f32 to f32; `Tile.dot(D=, Acc=)` | batched and grouped contractions, no transposes |
| Views | `.T`, `transpose(*axes)`, `_reshape`, `copy` | one spelling for permute, flatten, broadcast |
| softmax, cumsum | host versions in `lib/tensor_scan.py`; `Tile.softmax` is `todo()` | an elementary `[...] -> [...]` |
| Block subscripts | `x.max[2, 2]()` | brackets with the same role |

The two reduction defaults disagree, and the notation avoids the question by naming axes.

## 4. Design

```python
Tensor.ein(self, expr: str, *others: Tensor | Tile, op: Elementary | None = None, **sizes: int) -> Tensor
Tile.ein(self, expr: str, *others: Tile | Tensor, op: Elementary | None = None, **sizes: int) -> Tile
krn.ein(expr: str, *operands: Tensor | Tile | np.ndarray, op: Elementary | None = None, **sizes: int) -> Tensor | Tile
```

Rules:
- `op=None`: two operands contract their shared axes that the output omits (dot); one operand is identity. Anything else needs `op`, or the error names it.
- An axis in one input only, absent from the output, is a reduction and must be named. This keeps the paper's loud failure for typos.
- `Elementary` is an entry in one table keyed by function. It reuses `blocks.py`'s `BlockKind`: REDUCE for `[...] -> []`, KEEP for `[...] -> [...]`, MAP for unary, and two new kinds, CONTRACT and ZIP. The table, not a signature parse, gives arity.
- Binary ops are `operator.sub` and `operator.mul`, because krn has no module-level `sub` or `mul`. `softmax` and `cumsum` are lifted from `lib/tensor_scan.py` into the table.
- No `Acc=` or `D=` on `ein`. Contraction uses the `@` table; other precisions use `Tile.dot`. CONTRIBUTING rule 6 forbids opt-in switches.

Examples, host form unless noted:

```python
x.ein("a [b] -> a 1", op=sum)                        # row sum, kept as length 1
x.ein("a [b]", op=softmax)                           # softmax over each row
x.ein("b [...] -> b", op=mean)                       # mean over trailing axes
x.ein("b ..., b -> b ...", mu, op=operator.sub)      # broadcast a per-sample value back
a.ein("m k, k n -> m n")                             # GEMM
a.ein("k m, k n -> m n")                             # transposed GEMM, no .T
x.ein("b h w c -> b c h w")                          # NHWC to NCHW, a view
x.ein("b [n] -> b n", op=cumsum)                     # cumulative sum along n
x.ein("...", op=math.gelu)                           # elementwise GELU at any rank
x.ein("b [r] c -> b 1 c", op=sum)                    # sum over dimension 1, kept
q.ein("b q (h [c]), b k (h [c]) -> b q k h")         # batched multi-head scores
```

Layer norm over trailing axes, four launches for now:

```python
def layer_norm(x, eps=1e-5):
    mu = x.ein("b [...] -> b", op=mean)
    d = x.ein("b ..., b -> b ...", mu, op=operator.sub)
    var = (d * d).ein("b [...] -> b", op=mean)
    return d.ein("b ..., b -> b ...", (var + eps).rsqrt(), op=operator.mul)
```

Inside a kernel the vectorized axes stay in the loop, so GEMM keeps its K loop:

```python
for ks in pipelined(a.shape[1], 16):
    acc += a[rows, ks].ein("m k, k n -> m n", b[ks, cols])
```

## 5. Lowering

Parse at capture. A kernel's expression must be a string literal; capture parses it once per operand rank and shape constant and caches the frozen result. Solve lengths from operand shapes, `sizes` keywords and products for flattened groups. Classify each name: grid (output, unbracketed), argument (bracketed), contracted (dot), reduced (op), broadcast (output only).

Lower to existing pieces: permutations and flattenings become views (`layouts.md` says transpose and reshape are metadata-only when representable); grid axes become `block.tile` or `items`; a bracketed group becomes the tile dimension passed to an op; a reduction becomes `reductions.py` with the flattened group as its axis; a contraction transposes both operands to batch, M, K and K, N and calls `@` per block.

Lowers today:
- Device views, including `"b h w c -> b c h w"`. Strided views are accepted, with one xfail test (Tensor docstring).
- Host single-axis reductions and scans. `lib/tensor_reduce.py` takes ranks 1 to 3, so `ein` flattens to (outer, n, inner), which is what those kernels already do.
- Host 2-D matmul through `lib.matmul`, which takes `Matrix` operands.
- 2-D tile contraction inside kernels.

Needs work:
- Batched contraction. `lib.py` lists no batched matmul, and in-kernel `@` is 2-D.
- Tile transpose and Tile softmax, log_softmax. Both are `todo()`.
- Unary elementwise in kernels. `.map` is declared but never captured (fluent-chains roadmap).
- Reductions over a long axis inside one kernel. A KernelBench L1_040 row holds 4,194,304 floats, so the chunked loop with a carried accumulator must be emitted.
- Tile cumsum, concatenated outputs, and gather. Only scalar SIMT indexing exists.

Incremental plan:
1. Slice 1, front end only: `frontend/ein.py` holds parser, solver and op table. `Tile.ein` and `Tensor.ein` cover identity, single-group reductions and 2-D contraction, lowering only to existing ops. Evidence: L1_001 in its K-loop form, L1_016 as `"k m, k n -> m n"`, L1_047, and one attention example in `examples/working`.
2. Slice 2, host route: `krn.ein` lowers to `lib` calls (reduce, tensor_scan, matmul), cached by expression, shapes and dtypes. L1_023 and L1_089 become thin wrappers over existing calls.
3. Slice 3, compiler: batched dot over the grid, Tile transpose and softmax, `.map` capture, chunked reductions through the `chunks` loop from the roadmap, then fusion under fluent-chains rule 2.
4. Slice 4: concatenation and gather or scatter.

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
| L1_089 cumsum | 393 B, 12 lines | 100 B host | large once tile cumsum exists; `x.cumsum(axis=1)` already exists |

The eight problems barely use the axis plumbing the notation targets. The payoff sits in multi-head attention, grouped linear layers, layer norm over arbitrary trailing axes, pooling and reshape-heavy code. For GEMM or GELU the string is longer than the existing call.

## 7. Risks and open questions

- Errors: `EinSyntaxError`, `EinRankError`, `EinAxisError`, `EinOpError`, `EinRefusal`. Each names the operand, expected against actual, and the fix (CONTRIBUTING rule 14).
- Typing: `ty` cannot read the string. Shapes are checked at capture, return type stays `Tensor[E, *tuple[int, ...]]` as reductions do, and `...` needs a known rank, which `Tensor[T.f32, int, int, int]` gives but `*tuple[int, ...]` does not.
- Two spellings for elementwise work, `x.map(f)` and `x.ein("...", op=f)`. Rule 6 wants one. Decide before implementing.
- Error contracts differ: softmax raises on host and yields NaN on device. `ein` inherits both and must say so.
- CONTRIBUTING forbids placeholder bodies, but `tile.py` and `tensor.py` hold 115 `return todo()` bodies. Clarify the convention before adding stubs.
- Scope: einx's 43 entries are not the goal. One op table with about ten entries.
- Testing: CONTRIBUTING has no unit tests. Use examples, plus a Hypothesis property against NumPy `einsum` for contractions and explicit loops for the rest. Using einx as a dev-only oracle adds a dependency and is not recommended.
- Naming: `.ein` does not claim einx, and the paper asks that these notations not be called "Einstein-like". Document it as an index-string notation in the einops and einx style.
- License: einx is MIT. Write our own parser, cite the paper, and copy no code.
- Unspecified cases to refuse for now: a name repeated within one operand (diagonal), and an output name absent from every input without `sizes`.
- Host overhead: the cache lookup on each call must be measured against warm host time, which CONTRIBUTING benchmarks.

## Related prior art

- einsum (NumPy, Wiebe 2011): index strings for contractions, with an arrow mode; it does not vectorize other ops.
- einops (Rogozhnikov): rearrange, reduce and repeat with parenthesized flattening; a fixed op set defined by example.
- jaxtyping: symbolic shape names in annotations, checked at run time; no operations.
- Named tensors (PyTorch, Haliax): ops match axis names implicitly; no notation of their own.
- Dex (Paszke et al., 2021): typed index sets in a pointful language of its own, not embedded in Python.
- Halide: algorithm kept apart from schedule; krn's tile sizes as launch configuration make the same split.
