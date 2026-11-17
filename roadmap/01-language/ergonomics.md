## [~] Ergonomics: shorter kernels that read like Python {#lang-ergonomics}

Owner decisions of 2026-11-08 and 2026-11-09 (CONTRIBUTING rule 7). Kernels return their outputs, types are optional and inferred per call, templating is explicit when wanted, and names follow Python and the vendors' short spellings. Every feature gets one short example, which also joins the benchmark (#benchmark-examples). Refined just in time by its lead.

### [x] Returned outputs {#lang-returns}
`empty`, `empty_like` and `full` allocate what a kernel returns, at any rank, and `return y, z` returns tuples. Built by lanes T1 and T2; verified on NVIDIA (N1) and Apple. Evidence: `tests/integration/test_returns.py`, examples 000, 100, 220, 520, 600.

### [x] Optional, inferred types {#lang-inferred-types}
Unannotated parameters bind element type and rank per call; Python numbers adopt the type they meet and are range-checked at launch. Explicit annotations still check. Lanes T1, T2. Evidence: `tests/integration/test_inferred_types.py`.

### [x] Optional device {#lang-optional-device}
A call with NumPy arguments alone runs on `krn.device()`. Lane T1. Mixed devices are refused by name.

### [x] Aliases and `T.info` {#lang-aliases-info}
`T.vf32`, `T.mi8` and the rest of the 39 short names, plus `T.vfp`, `T.mfp`, `T.vint`, `T.mint`; `T.info(dtype)` merges finfo and iinfo. Lane E1; Mac-verified and card-verified (N4).

### [x] `u1` and the math names {#lang-u1-math-names}
`u1` replaces bool; `math.max`/`min` are the builtins; renames `recip`, `popc`, `clz`, `ffs`, `brev`, `saturating_add`, `math.cdiv`; `round`, `len`, `math.inf`. Lane E2; card-verified (N4). Examples 165, 203, 204.

### [~] Shape-first constructors {#lang-constructors}
**Do.** `empty`, `zeros`, `ones`, `full`, `eye`, `arange`, `linspace`, `tril`, `triu` and the `*_like` forms, shape first, on the host and in kernels. **Check.** One example per constructor on NVIDIA and Apple against NumPy.

State, 2026-11-13: host side built as #host-factories (`tensor`, `asarray`, `zeros`, `ones`, `full`, `eye`, `arange`, `empty` and the `*_like` forms, shape first); in kernels `zeros`, `full`, `eye`, `arange`, `empty`, `empty_like`. Open: `linspace`, `tril`, `triu`.

### [~] One loop grammar: `items`, `tiles`, `chunks` {#lang-loops}
**Do.** `items(x)` over a tensor at rank 1 to 3 (not `items(x.shape)`), a `tiles` loop replacing `block.tile`, `chunks` replacing `pipelined`, plus `range` and `enumerate`. **Check.** Examples rewritten to the new loops still pass; the old spellings are refused by name.

State, 2026-11-13: `chunks` exists and is exported (`test_exports.py`). Open: `items(x)` over a tensor at rank 2 and 3, `tiles` replacing `block.tile`, the removal of `pipelined`.

### [~] Tile sizes as launch configuration {#lang-tile-config}
**Do.** Tile sizes leave the kernel signature: `Tiles(...)` overrides at the call, heuristics choose on a miss, `.tune()` writes to the TuningDb; a per-variation cache keys each choice. Depends: #lang-loops. **Check.** GEMM and softmax examples run with no tile argument and with an override.

State, 2026-11-13: `Tiles(...)` overrides tile sizes at the call (examples 530, 535, 650). Open: the heuristic on a miss and `.tune()` into the TuningDb.

### [~] `x.map` and comprehension returns {#lang-map}
**Do.** `x.map(f)` as a chainable method, and a list comprehension as a kernel's return. **Check.** One example each, NVIDIA and Apple.

State, 2026-11-13: `x.map(f)` and `x.map_(f)` are chainable (examples 130 and 180). Open: a comprehension as a kernel's return.

### [ ] Type parameters {#lang-type-params}
**Do.** PEP 695 and 696 type parameters on kernels, bound by keyword at the call (`k[T=T.f16](x)` or the chosen spelling); the any-width aliases bind through them. **Check.** A templated kernel with input, output and accumulator types chosen separately.

### [~] `u1` array returns {#lang-u1-returns}
**Do.** A kernel returns a `u1` array, stored one per byte. **Check.** A mask example against NumPy `bool_`.

State, 2026-11-13: examples 190 and 165 return and use `u1` masks against NumPy on both Mac devices. Open: the second reader.

### [~] Public testing helpers {#api-testing-helpers}
Refs: 7, 8

Owner question, 2026-11-13: which helpers shorten kernels and examples. The examples repeat the same host harness: `np.testing.assert_*` on 318 lines in 134 files, `.numpy()` on 222, `level = f"[device {arch}]"` on 158 lines in 155 files, `for device in krn.devices()` on 70, a logger on 173, and a try/except/else-raise block for each expected refusal.

**Do.** A small public `krn.testing`: `assert_close(actual, expected)` with dtype-aware tolerances (a tolerance in the element type's epsilon and the accumulation length, never a magic number); `refuses(ErrorType, match=...)`, a context manager that fails if nothing is raised and checks the message (it replaces the try/except/else block and the bare `except` the example contract forbids); `each_device()` and a `device.label` property returning `"[device apple_m4]"`; a decorator `@krn.testing.on_each_device` that calls `main(device)` for every device of `krn.devices()` with logging configured; float64 oracles and `ulp_error` (the #accuracy-oracle helper). **Deliver.** `src/krn/testing.py` listed in the public manifest, one new example that uses every helper, and a conversion of the examples one folder of hundreds at a time after the helper passes its example. **Check.** Two or more working examples use each helper on both Mac devices; the converted examples keep every assertion they had.

State, 2026-11-13: built: `src/krn/testing.py` (`assert_close`, `refuses`, `label`, `each_device`, `on_each_device`) and `Device.label`, in the public manifest; example 012 uses every helper on both Mac devices. Open: a second example per helper (the helpers are not yet used by the other examples) and the conversion of the examples.

### [~] Use the vector and matrix aliases {#api-alias-adoption}
`krn.types` already defines `T.vf32`, `T.mf32` and the rest (`type vf32 = Vector[f32]`), used in one example, while 214 lines still write `Vector[T.f32]` and 126 `Matrix[T.f32]`. **Do.** Convert the examples and the docs to the aliases, mechanically, with the example contract and every assertion unchanged. **Check.** `rg -c "Vector\[T\.[a-z0-9]+\]" krn/krn.py/examples` prints nothing, and the sweep passes on both Mac devices.

State, 2026-11-13: done for examples 000 to 299 (82 files, 594 annotations, every file passing on both devices). Open: examples 300 to 999; eight files rewritten afterward (101, 106, 121, 126, 131, 136, 151, 226); and a defect: `T.mf32` fails row indexing `row_total(x[i])` on both devices where `Matrix[T.f32]` passes (example 157 keeps the long spelling), because capture's alias path and subscript path build different tensor types.

### [~] Whole-array expression returns {#api-whole-array-returns}
Depends: #output-fluent-array #return-python
The `items` loop `for i in items(n): out[i] = f(x[i])` appears 170 times in 70 examples. **Do.** An entry kernel can `return x + y`, `return x.sqrt()` and `return (x * w).sum(axis=-1)`: the declared Tensor methods (`sqrt`, `relu`, `softmax`, `where`) run and return a new array (lane z found they are refused). A `krn.map(f)` lifts a scalar function over arrays. **Check.** Two or more working examples return whole-array expressions on both Mac devices and agree with NumPy.

Ruling, 2026-11-13 (from the capture lane's investigation and the owner's rules): `return x + y` is refused at `capture.py` `require_expr` and `return x.sqrt()` at the `whole_tensor` pure branch, deliberately; the desugared form (`empty_like`, an `items` loop, `return out`) matches NumPy on both Mac devices. Implement the whole-array return as that desugaring: the host plans one global output per launch (#return-allocation), its shape is the NumPy broadcast of the operand shapes, its dtype is the operands' common dtype with Python literals adopting it (precisions never mix silently, rule 49: two different element types are refused by name unless the mixed-inputs contract admits the pair), and the result is a new array on the input device. Elementwise operators and the unary methods come first; reductions return after.

State, 2026-11-13: built for Vector: `return` of `+ - * /`, unary minus and `sqrt`, `relu`, `exp`, `abs`, `neg` lowers through `compiler/whole_array.py` with exact extents (`Axis.exact`), mixed element types refused by name; example 169 on both Mac devices. Open: Matrix outputs (8 by 8 tiles with masked ragged edges need capture support for non-fitting block tiles), length-1 broadcasting, reductions, `krn.map`, and one unverified chunk of the return-path integration files (two tests wait in `runtime/completion.py` `_queue.get()` until the timeout).
