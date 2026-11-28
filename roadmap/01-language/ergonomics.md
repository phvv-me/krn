## [~] Ergonomics: shorter kernels that read like Python {#lang-ergonomics}

Owner decisions of 2026-11-08 and 2026-11-09 (CONTRIBUTING rule 7). Kernels return their outputs, types are optional and inferred per call, templating is explicit when wanted, and names follow Python and the vendors' short spellings. Every feature gets one short example, which also joins the benchmark (#benchmark-examples). Refined just in time by its lead.

### [~] Shape-first constructors {#lang-constructors}
**Do.** `empty`, `zeros`, `ones`, `full`, `eye`, `arange`, `linspace`, `tril`, `triu` and the `*_like` forms, shape first, on the host and in kernels. **Check.** One example per constructor on NVIDIA and Apple against NumPy.

### [~] One loop grammar: `items`, `tiles`, `chunks` {#lang-loops}
**Do.** `items(x)` over a tensor at rank 1 to 3 (not `items(x.shape)`), a `tiles` loop replacing `block.tile`, `chunks` replacing `pipelined`, plus `range` and `enumerate`. **Check.** Examples rewritten to the new loops still pass; the old spellings are refused by name.

### [~] Tile sizes as launch configuration {#lang-tile-config}
**Do.** Tile sizes leave the kernel signature: `Tiles(...)` overrides at the call, heuristics choose on a miss, `.tune()` writes to the TuningDb; a per-variation cache keys each choice. Depends: #lang-loops. **Check.** GEMM and softmax examples run with no tile argument and with an override.

### [~] `x.map` and comprehension returns {#lang-map}
**Do.** `x.map(f)` as a chainable method, and a list comprehension as a kernel's return. **Check.** One example each, NVIDIA and Apple.

### [ ] Type parameters {#lang-type-params}
**Do.** PEP 695 and 696 type parameters on kernels, bound by keyword at the call (`k[T=T.f16](x)` or the chosen spelling); the any-width aliases bind through them. **Check.** A templated kernel with input, output and accumulator types chosen separately.

### [~] `u1` array returns {#lang-u1-returns}
**Do.** A kernel returns a `u1` array, stored one per byte. **Check.** A mask example against NumPy `bool_`.

### [~] Public testing helpers {#api-testing-helpers}
Refs: 7, 8

### [~] Use the vector and matrix aliases {#api-alias-adoption}
`krn.types` already defines `T.vf32`, `T.mf32` and the rest (`type vf32 = Vector[f32]`), used in one example, while 214 lines still write `Vector[T.f32]` and 126 `Matrix[T.f32]`. **Do.** Convert the examples and the docs to the aliases, mechanically, with the example contract and every assertion unchanged. **Check.** `rg -c "Vector\[T\.[a-z0-9]+\]" krn/krn.py/examples` prints nothing, and the sweep passes on both Mac devices.

### [~] Whole-array expression returns {#api-whole-array-returns}
Depends: #output-fluent-array #return-python
The `items` loop `for i in items(n): out[i] = f(x[i])` appears 170 times in 70 examples. **Do.** An entry kernel can `return x + y`, `return x.sqrt()` and `return (x * w).sum(axis=-1)`: the declared Tensor methods (`sqrt`, `relu`, `softmax`, `where`) run and return a new array (lane z found they are refused). A `krn.map(f)` lifts a scalar function over arrays. **Check.** Two or more working examples return whole-array expressions on both Mac devices and agree with NumPy.
