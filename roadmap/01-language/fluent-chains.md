## [~] Fluent chains {#fluent-chains}
Gate: A tile chain written in one statement, or through helpers, compiles to one expression per element on CPU and CUDA with the same bits as the unfused reference (the Apple GPU backend (Mojo) joins when it returns), and every fusion boundary names its step.
Files: src/krn/compiler/capture.py, src/krn/compiler/ir.py, src/krn/compiler/emit.py, src/krn/frontend/memory.py, src/krn/frontend/tile.py, src/krn/frontend/tensor.py, src/krn/errors.py, src/krn/compiler/debug.py, tests/frontend/test_fluent_*.py, tests/compiler/test_fluent_binding.py, tests/typing/chains_*.py, examples/working/contracts/arrays/13_fluent_chain.py
Depends: #api-values #lang-return-capture

Inside a kernel, `y = x.map(f).map(g).where(mask, 0.0).clip(0, 1)` is sugar for nested calls, `clip(where(mask, g(f(x)), 0.0), 0, 1)`. Capture expands each step through the helper-inlining path, and the whole statement becomes one expression per element: ten chained maps on one line make one loop body, with no temporaries in memory.

How it works:
- **Already fused today.** Tile expressions already fuse (`emit.py` `value()` builds one expression per element). Only reductions stage a block buffer.
- **Two gaps.** `.map` is declared (`frontend/memory.py:90`) but never captured. Every inlined helper binds its tile argument through `TileAssign` (`capture.py:3063`), which adds a block buffer and a barrier.
- **Binding.** A helper parameter used once becomes an alias, and one used twice becomes a per-element local. Neither costs a buffer.
- **Boundaries.** Naming a step (`t = f(x)`) is the explicit boundary.
- **Forcing fusion.** `@fused` (Proposed spelling) is a checked contract that refuses any step needing a boundary. There is no `inline=` keyword, since silent non-fusion is exactly what krn forbids.
- **Lambdas everywhere a function goes.**
  - `x.map(lambda v: v * 0.5 + 1.0)`.
  - `x.where(lambda v: v > 0.0, 0.0)`: a callable condition is applied to the receiver.
  - Any step that takes a function also takes a lambda, expanded by the same path as a named helper.
- **Every method has an in-place twin with a trailing underscore**, as in PyTorch: `map_`, `where_`, `exp_`, `clip_`, `add_`, `mul_` and the rest.
  - The plain form returns a new value: a new tile value, or new storage for a returned array.
  - The underscore form updates its receiver: a tile variable, or a slice of an argument tensor, so `x[rows, cols].exp_()` stores back into `x`.
  - When the in-place form is impossible, capture raises a compile error that names the step and the reason, never a silent copy. Impossible cases:
    - the receiver is a temporary and not addressable;
    - the step changes the dtype, as `to_()` across types or a comparison does;
    - the result's broadcast shape differs from the receiver's;
    - the receiver is a read-only argument;
    - the receiver overlaps another argument.

Detailed study: the researcher's report of 2026-11-05 (capture and emission anchors, prior art in Rust iterators, polars, Dr.Jit, Warp, JAX, Inductor, CuPy fuse, ArrayFire, Halide, Triton).

Fusion rule:
1. A tile operation joins its consumer's expression. A chain on one shape is one expression per element and one store.
2. A reduction or scan closes the current elementwise region. Its operand steps run inside its loop, its result is staged behind a barrier, and later steps form a new region in the same kernel.
3. A named binding, a matrix-product operand or a layout change is a region boundary. Helper parameters are aliases or per-element locals, never buffers.
4. `@fused` turns any boundary inside the helper into a refusal naming the step. Naming a step in the caller is the explicit boundary.
5. Fusion never reassociates, contracts or drops a checked operation. Each step keeps its span and its failure site.

Narrowing of rule 3, accepted by the owner on 2026-11-26 ("I approve the rest"): a binding read by more than one
statement, a matrix-product operand or a layout change is a region boundary. A binding read once, in place, by an
elementwise step of the same block joins its reader. Rule 4's "naming a step in the caller is the explicit boundary"
holds only for bindings read more than once.
- Why: krn now specializes the smallest unit, a small multi-statement helper per target, and every local of such a
  helper was a named binding. `math.erf` on Apple has five, so gelu in a tile kernel lowered to 23 regions with 23
  per-lane arrays of 32 and scalar stores.
- Evidence (the fold pass, `compiler/elementwise.py` in the IL copy, checked by an independent critic): gelu f32 at
  512 x 393216 on apple_m4 goes from 45.2 to 15.8 ms (medians of 30 synchronized calls, alternated), with one region,
  no arrays, and vector loads and stores. Of 28 placement cases on apple_m4 and neon, the fold changes nothing but two
  cases that expose an older Apple defect: a failing checked lane writes its wrapped value and drops neighbours in the
  wide store, with or without a binding. That defect is being fixed first.
- The built pass is stricter than the sentence: a name bound twice in the kernel, a value that loads a tensor and
  crosses a store, and a binding inside `try` stay boundaries.

```python
@kernel
def leaky[*S](v: Tile[T.f32, *S]) -> Tile[T.f32, *S]:
    return where(v > 0.0, v * 0.5, v * 0.01)

@kernel
def squash(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 256)
    out[rows, cols] = x[rows, cols].map(leaky).exp().where(lambda v: v < 4.0, 4.0).clip(-6.0, 6.0)

@kernel
def squash_in_place(x: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 256)
    x[rows, cols].map_(lambda v: v * 0.5).exp_().clip_(-6.0, 6.0)  # one fused read, one store back into x
```

Lanes:
1. #fluent-method-steps comes first, because it owns the split of `capture.py`'s `inline`.
2. After #fluent-helper-binding, these touch disjoint files and can run at the same time:
   - #fluent-tile-typing (stubs and typing fixtures);
   - #fluent-fused (`source.py`, the `capture.py` body walk);
   - #fluent-cache (runtime caches).
3. #fluent-lambdas needs #lang-closures. #fluent-inplace needs the typed stubs and adds the twins to `src/krn/frontend/tile.py` and `src/krn/frontend/tensor.py`.
4. #fluent-parity and #fluent-examples close the feature.

### [x] Method steps {#fluent-method-steps}

**Do.** `x.map(f)` and `x.where(c, y)` expand through the same path as `f(x)` and `where(c, x, y)`. Each step's error span points at its method name, not at the start of the chain.

**Needs.**
- `capture.py` `visit_Call` dispatch (around lines 1723–1800), with `method_to` (around 2788) as the pattern;
- `inline` (around 1924), split so a receiver already bound as a value can be expanded;
- `call_where` (around 2046), split into a value-based where;
- `errors.py` `Span.of` (32–35).

**Deliver.**
- `Builder.method_map` and `Builder.method_where`;
- an extracted `expand(module, fn, args, spans, site)` used by `inline`;
- `tests/frontend/test_fluent_steps.py`.

**Check.** `mb proc timeout 600 mb run --env krn krn-test -- tests/frontend/test_fluent_steps.py -q`. `x.map(f).map(g)` yields the same IR as `g(f(x))`, and an error on `.map(g)` reports the column of `map`. Failure cases:
- `x.map(3)` raises "map takes a device function, got int" at the argument;
- `x.where(x, 0.0)` raises the existing bool-condition message at the method.

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; all 105 examples exit 0 on apple_m4 and neon). Examples: 180_language_map_an_array_method.py:48-50 (`x.map(math.sqrt)`, `x.map(lambda v: v * 4.0).map(math.sqrt)` and `x.map(shift).map(math.sqrt)` asserted equal to NumPy); 130_language_chain_a_fluent_expression.py:42 and :46 (method `.map(leaky)` and method `.where(lambda ..., 4.0)` in the chain, asserted through the reference at 99). Not shown by an example: Accepting the success path. Not exampled: the error span at the method name and the refusals `x.map(3)` and `x.where(x, 0.0)`. No example asserts a span.

### [~] Helper binding {#fluent-helper-binding}
Depends: #fluent-method-steps #callable-binding

**Do.** An inlined helper's tile argument is an alias when its parameter is used once in the body, and a per-element local when it is used more than once. The local is emitted inside the element loop, with no buffer and no barrier. No tile argument is bound through `TileAssign`.

**Needs.**
- `bind_argument` and `assign_name` (`capture.py` around 2015–2035 and 3035–3063);
- `emit_TileAssign` and the element loop (`emit.py` around 739–760 and 981);
- `validity.py`, since a local carries its validity;
- `emulator/emulate.py`.

**Deliver.**
- One IR node `Local(var, value)`, evaluated per element (`ir.py`);
- its emission in the element body;
- an `explain` row;
- `tests/compiler/test_fluent_binding.py`, which counts buffers and loops in the generated kernel text.

**Check.** A ten-helper chain generates one loop and zero buffers on the CPU. A helper that uses its argument twice (the sigmoid form) generates one per-element local and no buffer. The CPU and the emulator agree bit for bit on 1000 ragged f32 values. Failure case: a helper with a named statement still stages that name, and the test names the line.

### [~] Tile typing and conditionals {#fluent-tile-typing .contract}
Depends: #api-shapes #fluent-method-steps

**Do.**
- Helper parameters are annotated `Tile[...]` or left unannotated; a scalar annotation on a tile argument is refused, with the fix named.
- A tile conditional `a if c else b` lowers to `Select`.
- The stubs are corrected:
  - `map` is typed over the tile (`Callable[[Tile[T, *S]], Tile[U, *S]]`);
  - `where` is also a method;
  - reductions get overloads on `keepdims: Literal[True]` and `Literal[False]`;
  - binary results take the broadcast shape.

**Needs.**
- `exact()` (`capture.py` around 802–812), `bind_argument`, and `visit_IfExp` (around 1460–1471);
- `frontend/memory.py` (`Tile.map` around 90, `where` around 373);
- the reduction and binary stubs in `src/krn/frontend/tile.py` and `src/krn/frontend/tensor.py`, written by hand (#fluent-decision-handwritten).

**Deliver.**
- `tests/typing/chains_ok.py` and `chains_bad.py`, in the harness of #api-shapes;
- refusal rows in `tests/frontend`.

**Check.** ty and pyrefly pass `chains_ok.py`. `chains_bad.py` is flagged on the expected lines:
- a rank-changing reduction typed with the same rank;
- a scalar-annotated helper applied to a tile;
- a map result of the wrong dtype.

Failure case: removing the `keepdims: Literal[True]` overload makes the ok file fail on its named line.

### [x] Fused contract {#fluent-fused}
Depends: #callable-effects #fluent-helper-binding

**Do.** With `@fused` (Proposed spelling) on a device helper, every step must join the caller's expression. Capture refuses at the first step that needs a region boundary (named binding, barrier, reduction, store, scan, matrix staging, layout change), naming the step and its span.

**Needs.**
- `check_decorators` (`source.py` around 194–197);
- the body walk in `inline`;
- the effect summary from #callable-effects.

**Deliver.** `Builder.check_fused(fn)`, called before expansion. Its message: "`t = ...` in @fused helper `f` would end the fused expression: remove the name or drop @fused".

**Check.** A `@fused` helper containing a reduction raises that message on its line. A `@fused` elementwise helper gives the same bits as the undecorated one. Failure case: the sigmoid form with a named intermediate is refused under `@fused`.

### [~] Chain cache {#fluent-cache}
Depends: #callable-cache #fluent-helper-binding

**Do.**
- Key capture artifacts by transitive source identity and normalized IR (folded constants, dtypes, shapes).
- Keep program artifacts keyed by their generated source.
- Document that a Python literal in a chain is code: use a scalar parameter for values that change.
- Use the full sha256 digest for every disk cache: the CUDA cubin cache and, when it exists, the llvmlite CPU backend's cache.

**Needs.** `runtime.py` (around 980 and 1035), `cuda_backend.py` (around 682), `settings.py` (around 292).

**Deliver.** A capture key function and `tests/runtime/test_fluent_cache.py`.

**Check.** Launching the same chain three times on new arrays compiles once. Changing the literal 0.5 to 0.25 compiles again. A runtime scalar `s: T.f32` in `mul(s)` compiles once for all its values. Two identical helpers in different files share one program.

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; all 105 examples exit 0 on apple_m4 and neon). Examples: 130_language_chain_a_fluent_expression.py:46 (`.where(lambda v: v < 4.0, 4.0)`, callable condition at a method step, asserted via the reference at 99); 180_language_map_an_array_method.py:35 and :49 (`x.map(lambda v: v * 4.0).map(math.sqrt)`, asserted equal to NumPy); 505_tiles_keep_the_block_shape.py:43 and :88-89 (`map_[2, 2](lambda b: ...)` centers blocks in place, asserted block by hand and against center()). Not shown by an example: Accepting the lambda-step clause. Not exampled: bit equality with two named helpers, and the refusal of a lambda that calls a host function (np.exp).

### [~] Lambda steps {#fluent-lambdas}
Depends: #lang-closures #fluent-method-steps

**Do.** Every fluent step that takes a function also takes a lambda: `map`, `where` with a callable condition, and any later callback step. A lambda expands exactly like a named helper, binding through the aliases and locals of #fluent-helper-binding. A capture of an outer kernel value is admitted on the same terms as #lang-closures.

**Needs.**
- The lambda refusal at `capture.py` (around 743), which #lang-closures replaces;
- `Builder.method_map` and `Builder.method_where` from #fluent-method-steps.

**Deliver.**
- Lambda expansion in the fluent path;
- `x.where(callable, other)` meaning `where(callable(x), x, other)`;
- tests in `tests/frontend/test_fluent_steps.py`.

**Check.** `x.map(lambda v: v * 2.0).map(lambda v: v + 1.0)` yields the same IR and bits as two named helpers. `x.where(lambda v: v > 0.0, 0.0)` equals `where(x > 0.0, x, 0.0)`. Failure cases:
- a lambda with a statement body cannot be written in Python, so nothing to refuse there;
- a lambda that calls a host function (`np.exp`) raises the existing "unsupported call" message at the lambda's column.

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; all 105 examples exit 0 on apple_m4 and neon). Examples: 130_language_chain_a_fluent_expression.py:65 (`x[rows, cols].map_(lambda v: v * 0.5).exp_().clip_(-6.0, 6.0)` stores back into x; the stored result is asserted at 135); 130:71 and :121-127 (`(x[rows, cols] + 1.0).exp_()` refused at capture, before any device work, with "`exp_` updates a tile variable or a tensor slice in place" and "use `exp`" asserted); 120_language_mutate_arrays_and_tiles_with_stores.py:34 and :46-53 (named tile twin `tile.sqrt_()` stores back; the columns outside the tile are asserted unchanged). Not shown by an example: Accepting the receiver-store and temporary-refusal clauses. Not exampled: the dtype-change refusal (`.to_(T.i32)` on f32), the broadcast-size refusal, and `t = x[r, c]; t.map_(f)` leaving x unchanged.

### [~] In-place twins {#fluent-inplace}
Depends: #fluent-method-steps #fluent-tile-typing

**Do.** Every fluent method has a trailing-underscore twin that updates its receiver: `map_`, `where_`, the unary math (`exp_`, `sqrt_` and the rest), `clip_`, `fma_`, and the binary operations (`add_`, `mul_` and the rest).
- The receiver is a tile variable, or a slice of a writable argument, which stores back.
- A chain of twins fuses into one read and one store.
- The plain form never writes its receiver.
- Every impossible case is a compile error naming the step:
  - a temporary receiver;
  - a dtype change;
  - a broadcast to a larger shape;
  - a read-only argument;
  - an overlap with another argument, following the launch-overlap decision in #language.

**Needs.**
- `src/krn/frontend/tile.py` and `src/krn/frontend/tensor.py`, which already declares the in-place unary forms; write every other twin there, each as its own `def` returning the receiver's type;
- `fluent()` (`capture.py` around 2820–2840), which today requires a variable;
- the slice-store path for tensor arguments;
- the written-argument effects of #callable-effects, if present (otherwise mark the argument written directly).

**Deliver.**
- The twins in `frontend/tile.py` and `frontend/tensor.py`, each returning the receiver's type;
- capture of slice receivers as a store;
- `tests/frontend/test_fluent_inplace.py`.

**Check.** `x[r, c].exp_().clip_(0.0, 1.0)` on the CPU changes `x` and nothing else, with one load and one store per element in the generated kernel text. `t = x[r, c]` followed by `t.map_(f)` changes `t` and not `x`. Failure cases, each raising the named error at the step's column:
- `(x[r, c] + 1.0).exp_()`: a temporary receiver;
- `x[r, c].to_(T.i32)` on f32: a dtype change;
- `x[r, c].add_(row_vector_of_other_shape)`, where the broadcast is larger than the receiver: a shape change.

Triage, 2026-11-12: built, its proof to redo. src/krn/frontend/tile.py defines exp_, map_, where_, clip_, add_, sqrt_, fma_, mul_, sub_ and div_ (one def each); tensor.py has most twins; Tensor has no map or map_. Example 130 and notebook 115 exist. The three named refusals and the x[r,c] integration case were not run. Next proof: integration case: x[r,c].exp_().clip_(0.0, 1.0) changes x only; (x[r,c]+1.0).exp_() raises the named error; .to_(T.i32) on f32 raises.

### [x] Replace helpers {#fluent-replace}
Depends: #fluent-method-steps

**Do.** Add small named shorthands for the most common `where`. Each fuses like any other step, and #fluent-inplace gives each one its underscore twin (`replace_lt_` and so on).
- `x.replace_lt(t, v)` means `where(x < t, v, x)`;
- `replace_le`, `replace_gt`, `replace_ge`, `replace_eq` and `replace_ne` follow Python's operator names;
- `x.replace_nan(v)` replaces NaNs and is admitted only for float dtypes.

**Needs.** `Builder.method_where` from #fluent-method-steps; `src/krn/frontend/tile.py` and `src/krn/frontend/tensor.py` for the declarations; the comparison typing in `visit_Compare` (`capture.py` around 1404).

**Deliver.** The methods, declared by hand in `frontend/tile.py` and `frontend/tensor.py`, plus tests in `tests/frontend/test_fluent_steps.py`.

**Check.**
- `x.replace_lt(4.0, 4.0)` yields the same IR and bits as `where(x < 4.0, 4.0, x)`.
- `x.replace_nan(0.0)` on `[nan, 1.0]` gives `[0.0, 1.0]`.
- Failure case: `replace_nan` on an i32 tile raises a capture error naming the dtype and suggesting a float conversion.

Proposed: argument order `(threshold, value)` and the names above.

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; two readers). Examples: 111:67, 111:72 (replace_lt, le, gt, ge, eq, ne equal np.where bit for bit on a threshold-hit tile; replace_lt_ stores the same bits); 167:67 (replace_lt(4.0, 4.0) equals where(x < 4.0, 4.0, x)); 167:72-73 (replace_nan bits); 167:79 (replace_nan on an i32 tile refused, message asserted). Not shown: Both examples assert bits on both devices. Unshown Deliver-only detail: the fusion claim (IR equality is not compared, bits only). The argument order is still marked Proposed in the item.

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; two readers). Examples: 106:78 (float32 chain x * a + b equals NumPy bits on both devices); 106:97-98 (ZeroDivisionError note names the division's own line and "block 0, thread 1"); 106:99 (lanes 0, 2, 3 keep their results); 172:65 (one compiled key across devices); 172:73, 79, 83 (outputs equal the float32 reference bit for bit). Not shown: Mac parity and failure-site notes are shown by two examples. Silo-pending: the CUDA lane and the 2^-24 contracted-chain row. The emulator is not evidence under the krn rules.

### [~] Backend parity {#fluent-parity}
Depends: #num-fma #checked-error-boundary #fluent-helper-binding #fluent-inplace

**Do.** The CPU backend, CUDA (the cuda-python backend) and the emulator run the same chain with equal bits, and each checked operation in it keeps its failure site. The Apple GPU backend (Mojo) joins when it returns.

**Needs.** The expression printers of the NVVM printer (`_internals/nvvm/scalars.py`); `validity.py`; `emulator/emulate.py`.

**Deliver.** `tests/frontend/test_fluent_parity.py` across the backends, plus a hardware row: CUDA as a job on silo.

**Check.** For a ten-step chain, the bits agree across the emulator and CUDA (and the llvmlite CPU backend when it exists) on 1000 ragged f32 values, and a multiply followed by an add inside the chain equals two roundings. Failure case: a contracted chain differs by 2^-24 on CUDA, and the test reports the step.

### [~] Explain and examples {#fluent-examples}
Depends: #fluent-cache #fluent-parity #fluent-fused

**Do.** `Kernel.explain` lists each step with its span and each region boundary with its reason. The chain examples are flat files in `examples/working`: `122_language_fluent_chain_helpers_and_explained_steps.py` shows the explained steps and the region boundary reason on every device, and `130_language_chain_a_fluent_expression.py` shows the ten-step chain.

**Needs.**
- `compiler/debug.py` `Explanation` (around 76);
- the NVVM printer's source locations (line info);
- debug builds that print each step as a per-element local with its own source location (`lineinfo=True`, libNVVM `-generate-line-info`) and, on the CPU backend, the Python source line.

**Deliver.** The example files, the `Explanation` rows, and a README line and a CHANGELOG line.

**Check.** `mb proc timeout 300 mb run --env krn python krn/krn.py/examples/working/contracts/arrays/13_fluent_chain.py` matches numpy on the CPU and lists ten steps with their columns. Failure case: a boundary step prints its reason.

### [x] Decided: Whole tile map {#fluent-decision-whole-tile .decision}

`x.map(f)` applies `f` to the whole tile, exactly as `f(x)`, through one expansion path for helpers, lambdas (after #lang-closures), krn math functions and intrinsics. The scalar-function wording in `memory.py:90` and the planned quadrature example (`science-translations.md`) are respelled with tile types. Taken by the manager on 2026-11-05 from the owner's description of fluent chains as inlined helper calls; reversible at the milestone review.

### [x] Decided: Sum without axis {#fluent-decision-sum-all .decision}

`.sum()` with no axis reduces every element, as numpy, torch and polars do, once rank-0 results exist (#reduce-native). Until then the explicit axis stays required. Taken by the manager on 2026-11-05; reversible at the milestone review.

### [x] Decided: Hand-written fluent surface {#fluent-decision-handwritten .decision}

The fluent methods of tiles and tensors are declared by hand in `src/krn/frontend/tile.py` and `src/krn/frontend/tensor.py`, each as its own `def` with its signature, overloads and docstring, and krn keeps no generator of functions or methods (the owner's rule of 2026-10-09; the generator `krn._internals.codegen.ops` was removed with the owner on 2026-11-06, "simpler, more general"). A generator of data tables from a pinned standard, such as `src/krn/data/_unicode_codegen.py`, generates no functions and stays. They live in two classes, `Tile` (`src/krn/frontend/tile.py`) and `Tensor` (`src/krn/frontend/tensor.py`), one class per module with members in alphabetical order. Mainboard no longer limits a module's length (owner, 2026-11-06), and krn turns ALL-CLAS0003 off, since it counts every overload. The two classes become one when #module-tensor makes `Tile` an alias of `Tensor`.
