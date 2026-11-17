## [~] krn.types — Language and module boundaries {#language}
Gate: Numerical contract agreed; changes stay before release where possible.
Files: src/krn/__init__.py, src/krn/debug.py (new, moved from compiler/debug.py), src/krn/errors.py, src/krn/types/ (new package: __init__.py, numbers/__init__.py, numbers/scalar.py, numbers/integer.py, numbers/floating.py, string.py, tensor.py), src/krn/math/__init__.py, src/krn/memory.py (new), src/krn/groups/ (moved from frontend/groups/), src/krn/atomics.py (moved from frontend/atomic.py), src/krn/asyncio/__init__.py (new), src/krn/runtime/__init__.py, src/krn/runtime/validate.py (new), src/krn/runtime/runtime.py, src/krn/backends/cuda_python.py, src/krn/linalg/ (new package: __init__.py, sparse.py, sparse_build.py), src/krn/quantization.py (new), src/krn/_internals/__init__.py, src/krn/_internals/unicode_tables.py (moved), src/krn/compiler/capture.py, src/krn/compiler/exits.py (new), src/krn/compiler/source.py, src/krn/_internals/nvvm/ (the NVVM printer), src/krn/compiler/ir.py, src/krn/emulator/emulate.py, src/krn/frontend/kernel.py, src/krn/frontend/memory.py, src/krn/frontend/numerics.py (split into types/), src/krn/frontend/tile.py, src/krn/frontend/tensor.py, src/krn/_internals/public_api.py (new), tests/public_api.json (new), tests/test_public_surface.py, tests/test_project_scope.py (new), tests/test_standard_modules.py (new), tests/kernels/control.py (new), tests/kernels/values.py (new), tests/frontend/test_control_flow.py (new), tests/frontend/test_values.py (new), tests/frontend/test_constants.py (new), tests/frontend/test_number_protocols.py (new), tests/frontend/test_framework_cases.py (new), tests/frontend/test_annotations.py (new), tests/frontend/test_array_meaning.py (new), tests/frontend/test_exports.py (new), tests/frontend/test_floating.py (new), tests/frontend/test_index_failures.py (new), tests/compiler/test_escape.py (new), tests/test_exports_honesty.py (new), tests/typing/ (new), src/krn/_internals/escape.py (new), tests/runtime/test_launch_validation.py (new), tests/helpers/units.py, pyproject.toml, README.md, CHANGELOG.md, examples/ (07_python_in_kernels.py, 08_helper_functions.py and the files that import moved names)

Feature summary: a kernel is typed Python, and this feature makes the Python it accepts exact and the names it imports stable. Loop `else`, `break`, `continue`, short-circuit `and`/`or`/`any`/`all`, `match`, `-inf` and return syntax either behave like Python on every backend and the emulator or are refused with an explained error, and the silent miscompiles found while refining (a `while ... else` that drops its `else`, a `range` bound re-read on every pass, an `if/else` that returns in both branches of an inlined helper) are fixed. The public surface becomes a checked manifest: one home for each name (`krn.types`, `krn.math`, `krn.memory`, `krn.groups`, `krn.atomics`, `krn.debug`, `krn.linalg`, `krn.quantization`), no exported placeholder that raises, no example or documentation snippet importing a private module, and one array type `Tensor[dtype, shape, space]` with `Tile` as the alias for a static-shape register tensor (decided).

The plan wins over the code in these places, which the tasks change: `krn.debug` is only an attribute (`import krn.debug` fails) and `krn.compiler.api` is what 27 examples import; the root `krn` namespace exports about 45 of its 115 names whose homes are modules (`warp`, `atomic`, `zeros`, `exp`, `Debug`, `formats`); `exp`, `exp10` and `log10` exist twice (`krn.exp is not krn.math.exp`); `requires`, `intrinsic`, `chunks` and `full` raise `NotImplementedError("API sketch")` when imported or called; a returned value of an entry kernel is dropped (`return y`) or fails with `expected a value, got a tensor` (`return x + 2`).

Shared files, and the order that serializes them. `src/krn/__init__.py`, `tests/test_public_surface.py` and `tests/public_api.json` are edited by the module chain only, one task after the other: #api-stub-honesty and #api-dlpack-honesty (they edit the exports table and `memory.py` only), then #api-exports, #module-internals, #lang-public-definitions, #api-export-list, #module-integer, #module-floating, #module-string, #module-tensor, #module-math, #module-execution, #module-runtime, #lang-linalg-home, #lang-quantization-home, #lang-reserved-modules, #module-extensions, #lang-debug-module, #lang-module-summaries, #api-client-check, #lang-internals-move. #api-exports, the first to edit the root module, waits for #device-public-surface and #config-flat, the other features that edit it. `src/krn/compiler/capture.py` is edited in separate methods by the language tasks in this order, so merges stay mechanical: #control-condition (`stmt_For`, `stmt_While`), #lang-return-capture (`kernel`, `inline`, `stmt_Return`), #control-break (`stmt_For`, `stmt_While`, `items`, new `stmt_Break` and `stmt_Continue`), #control-loop-else (`stmt_For`, `stmt_While`), #control-shortcircuit (`visit_Compare`, `fold`), #control-match and #lang-match-runtime (`stmt_Match`), #lang-closures (`stmt_FunctionDef`, `visit_Lambda`, `inline`), #lang-values-refusals (`visit_Subscript`, `bind_argument`), #lang-const-inf (`package_value`, `visit_UnaryOp`), #lang-const-struct (`bind_types`, `struct_types`), #api-capture-effects (`package_value`, `stdlib_hint`), #api-index-failures (`visit_Subscript`), #module-standard (`stmt_For` fallback message, `stdlib_hint`). `tests/kernels/control.py` and `tests/frontend/test_control_flow.py` are created by #control-condition and extended by the later control tasks, each of which depends on the previous one that writes them. `compiler/ir.py` is touched only by #api-exports (one field on `Zeros`).

Lanes. These run at the same time because they own disjoint files; tasks inside a lane run in order. (1) Control flow and values in `compiler/capture.py`: #control-condition, then #lang-return-capture and #control-break, then the rest in the order above. (2) Exports and modules: the chain above. (3) Arrays and launch validation, after #module-tensor: #lang-array-contract, #api-shapes, #api-views, #api-launchers, #api-packed. (4) Annotations: #lang-annotations-host and #lang-annotations-capture touch `frontend/kernel.py`, `runtime/runtime.py`, `emulator/emulate.py` (one line each) and `compiler/source.py`. (5) Contracts that add tests only: #api-promotion-cases, #api-broadcast-cases, #language-constraints, #module-standard.

Commands. Every check runs from `/Users/pedro/Developer/projects`. `T` below stands for `mb run --env krn python -m pytest -q -p no:cacheprovider --no-cov`, and a path like `kt/frontend/test_x.py` stands for `krn/krn.py/tests/frontend/test_x.py`. Device-free rows run on the Mac mini; Apple GPU rows wait for the Apple GPU backend (Mojo); CUDA rows run on the RTX 5080 host as a job: `mb job submit --on silo --wait --yes -- mb run --env krn krn-hardware -k <expression>` (silo is synced by #tooling-hosts). A throwaway probe goes in `/tmp`, never in the tree.

### [~] Agree on module ownership {#module-tree .contract}
Refs: 7, 8

**Do.** Fix, in one table that the manifest test enforces, which public module owns which name, and make the table true. A module is public exactly when `tests/public_api.json` lists it; everything else is private, whatever its folder. Done when the children below are done.
**Needs.** The children. Today: `krn.math`, `krn.fast.math`, `krn.itertools`, `krn.functools`, `krn.hashlib`, `krn.collections`, `krn.errors`, `krn.emulate`, `krn.profile` import (`krn.intrinsics` was deleted on 2026-11-12: its portable bit and dot operations are in `krn.math`, its raw NVIDIA SIMD in `krn.lang.nv`); `krn.debug`, `krn.types`, `krn.memory`, `krn.groups`, `krn.atomics`, `krn.linalg`, `krn.quantization`, `krn.nn`, `krn.unicode` do not (verified with `importlib.import_module`); `krn.asyncio` is a namespace package without `__init__.py`.
**Deliver.** The table (Proposed destinations; a module is named in the task that creates it):

| Public module | Content | Task |
|---|---|---|
| `krn.types` (`krn.T` is this module) | number, string and tensor descriptors | #module-types |
| `krn.math`, `krn.fast.math` | one operation vocabulary, precise and approximate | #module-math |
| `krn.memory`, `krn.groups`, `krn.atomics` | movement and constructors, scopes and collectives, atomic operations | #module-execution |
| `krn.runtime` (`krn.host` stays the root spelling), `krn.asyncio`, `krn.profile` | runtime ownership, awaitable helpers, profiling facade | #module-runtime |
| `krn.linalg`, `krn.quantization` | dense and sparse algebra, block formats | #module-libraries |
| `krn.unicode`, `krn.nn` | reserved for the text and neural features | #lang-reserved-modules |
| retrieval and serving | separate packages | #module-extensions |
| `krn.debug` | inspection window | #lang-debug-module |
| `krn._internals` | private implementation | #module-internals |

**Check.** The checks of the children; `T kt/test_public_surface.py` is the shared gate.

#### [~] krn.types {#module-types}
Refs: 7, 8

**Do.** Descriptors live in `krn.types`, and `krn.T` stays the concise namespace: `krn.T is krn.types`, so `T.f16`, `T.fp.min`, `T.acc(T.f16)`, `T.name(t)` and `T.Scalar` keep working. Internal modules organize the implementation without a second public constructor for the same type. Done when its four children are done.
**Needs.** Today the descriptors are in `frontend/dtypes.py` (the `T` namespace), `frontend/types.py` (short names, imported as `from krn.frontend.types import f32` inside two source strings of example 07 and by tests), `frontend/numerics.py` (595 lines) and `frontend/memory.py`.
**Deliver.** Nothing of its own; the children create `src/krn/types/`.
**Check.** The checks of the children.

##### [x] numbers.integer {#module-integer}
Depends: #api-export-list #num-divzero-capture
Refs: 7, 8

**Do.** Create the package `src/krn/types/` and move the scalar base and the integer descriptors there: signed and unsigned widths with their conversions, overflow rule and packed lanes, so `krn.types.numbers.integer` owns `uint`, `sint`, `Integer`, `Idx`, the aliases `u1`..`u64` and `i2`..`i64`, and `Packed`, `i8x4`, `u8x4`, `i16x2`, `u16x2`.
**Needs.** `frontend/numerics.py` (`Scalar`, `Integer`, `uint`, `sint`, `Packed` and its four lane types, the integer aliases, `todo`), `frontend/dtypes.py` (the `T` namespace and `name = name_of`), `frontend/types.py`, `compiler/dtypes.py` (imports `krn.frontend.numerics`), `tests/test_public_surface.py`. #num-divzero-capture has already edited the `uint`/`sint` docstrings and added `sint.__floordiv__` and friends; move that text unchanged.
**Deliver.**
- `types/__init__.py` (the content of `frontend/dtypes.py`, importing from the new modules), `types/numbers/__init__.py`, `types/numbers/scalar.py` (`Scalar`, `todo`), `types/numbers/integer.py`. Delete `frontend/dtypes.py` and `frontend/types.py`; no alias is left behind.
- Rewrite every import of the moved names in `src/`, `tests/` and `examples/` with `src/krn/_internals/public_api.py move` (from #api-export-list; `ast` positions, not regexes; review `git diff --stat`, not each line): `from krn.frontend.types import f32` becomes `from krn.types import f32`, `from krn.frontend import dtypes as T` becomes `from krn import types as T` in `krn/__init__.py` with `T = types`.
- Root `krn.__init__` keeps the short names `f32`, `u8`, ... and `T`; `krn.types` is listed in `tests/public_api.json`.
**Check.** `T kt/test_public_surface.py kt/frontend/test_numbers.py kt/compiler/test_dtypes.py` pass, then `T kt` (the whole device-free suite) shows no new failure against the baseline taken before the move. `mb run --env krn python -c "import krn.types as t, krn; assert krn.T is t; assert t.numbers.integer.uint is not None"` exits 0. Failure case: `from krn.frontend.types import f32` raises `ModuleNotFoundError`.

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; all 105 examples exit 0 on apple_m4 and neon). Examples: 000_baseline_hash_integers_on_a_device.py:35, 43, 48 (u32 multiply wraps; hash bit-exact against NumPy on device; sweep exit 0, 2 device lines); 200_numerics_count_bits_and_use_scalar_math.py:89, 97 (integer bit counts of u64 values checked against Python; sweep exit 0, 8 device lines). Move verified: src/krn/frontend/dtypes.py and types.py are gone; src/krn/types/numbers exists. Not shown by an example: none. Note: examples check the integer behavior, not the module location; the location is verified by the source tree.

##### [x] numbers.floating {#module-floating}
Depends: #module-integer
Refs: 7, 8

**Do.** Move the float, complex and low-precision descriptors to `types/numbers/floating.py`, give every descriptor a readable name and an explicit statement of what it supports, and make storage and arithmetic separate facts: a type that can be stored, loaded and converted but not computed on is refused in arithmetic with an explained error instead of being silently computed through another width.
**Needs.** `frontend/numerics.py` (`FloatingPoint`, `fp`, the convention classes `ieee`, `fn`, `fnuz`, `fnu`, `nonan`, `cfp`, `c32`/`c64`/`c128`, the `f4e2m1`..`f64` aliases, `Selector`, `FloatPick`, `Accumulator`, `acc`, `FloatInfo`, `product_type`, `widens_to`, `name_of`), `compiler/dtypes.py` (`Dtype`, `FLOAT_NAMES`), `runtime/runtime.py` `numpy_dtype` and `CPUDevice.empty` (`T.bf16`, `T.f4e2m1`, `T.f8e4m3fn` raise `TypeError: krn.frontend.numerics.fp[typing.Literal[8], ...] has no host representation on a CPU`, verified), `compiler/narrow.py`. `#complex-arithmetic` (basic-math) depends on this task: `T.c64` is `unsupported annotation` in a kernel today (verified).
**Deliver.**
- `types/numbers/floating.py`; `Selector`, `FloatPick`, `Accumulator`, `acc`, `FloatInfo` keep their code and move with it.
- A property `Dtype.arithmetic` in `compiler/dtypes.py` (Proposed, derived from the existing fields so `Dtype` equality does not change): true for integers, `bool`, Python numbers and floats of 16 bits or more; false for the 8-bit and narrower floats and `e8m0`. `Builder.binary` (L1498), `visit_UnaryOp` and the `Math` calls check it: arithmetic on a type whose flag is false (`x[i] + y[i]` with `T.f8e4m3fn`, which captures today without a word, verified) raises a `CaptureError` that names the type, says "stored and converted, not computed", and shows `x.to(T.f32)`. `.to`, loads, stores, comparisons of bit patterns through conversion and the matrix-unit operands (`mma`) stay allowed. The complex descriptors (`c32`, `c64`, `c128`) move with the others and stay unsupported in kernels, with an explained error (`complex types are planned: #complex-arithmetic`) instead of `unsupported annotation`; no `Kind.COMPLEX` is added here.
- Every `TypeError`/`CaptureError` that prints a dtype uses `T.name(dtype)` (`u4`, `f8e4m3fn`), never `krn.frontend.numerics.uint[typing.Literal[4]]`; the host-representation message adds what to do (`install ml_dtypes` for `bf16`, or allocate the storage dtype and convert).
- Imports rewritten as in #module-integer.
**Check.** `T kt/compiler/test_narrow.py kt/frontend/test_generics.py kt/test_public_surface.py` pass. New rows in `kt/frontend/test_floating.py` (new file of this task): a kernel adding two `T.f8e4m3fn` tensors raises `CaptureError` matching `stored and converted, not computed.*to\(T.f32\)`, and the same kernel with `x[i].to(T.f32) + y[i].to(T.f32)` captures; `CPUDevice.empty(T.u4, 8)` raises a `TypeError` whose text contains `u4` and does not contain `Literal`.

##### [~] string {#module-string}
Depends: #module-integer
Refs: 7, 8

**Do.** Define the public text and encoded-buffer types in `types/string.py`, with code-point semantics kept apart from code-unit storage and grapheme operations explicit, and leave the operations to the text milestone.
**Needs.** `data/strings.py` (`Strings`, `Documents`, `OtherStrings`, `Unicode`; positions are code points unless the name says bytes, i32 offsets, validity always allocated), `data/columns.py`, `data/unicode_tables.py` (moved by #module-internals).
**Deliver.**
- Move the three `@struct` types and their methods to `types/string.py`; `data/strings.py` imports them. Their docstrings state the three layers once: storage is UTF-8 code units (bytes), the default unit of every position and length is the code point, and a grapheme operation exists only under the name `graphemes` (Proposed), refused today with `CaptureError("grapheme clusters need the Unicode boundary tables of #text-graphemes")`.
- `krn.types.string` listed in `tests/public_api.json`; no new constructor.
**Check.** `T kt/data/test_strings.py kt/test_public_surface.py` pass unchanged (same results as before the move). `mb run --env krn python -c "from krn.types.string import Strings, Documents"` exits 0. Failure case: `Strings.graphemes` captured in a kernel raises the explained `CaptureError`.

##### [-] tensor {#module-tensor}
Depends: #module-floating #module-string
Refs: 7, 8

**Do.** Make the decided single array type real on the typing surface: `Tensor[dtype, shape, space]`, `Tile` the alias of a static-shape register tensor, `Vector`/`Matrix`/`Tensor3` kept, and one set of fluent operations. Shape, strides, memory space, mutability and ownership are the vocabulary; host handles are distinguished from register and shared values by the `space` argument, not by a second class.
- Owner, 2026-11-06: merge them, with `Tile` a type based on `Tensor`. It is the alias of a register-space `Tensor`, not a subclass: a subclass would lose its own type through every operation (Python has no higher-kinded types, and `Self` takes no arguments), while one class whose returns keep the receiver's space parameter (`Tensor[U, *S, Sp]`) gives a tile back a tile. If no spelling of the probe below keeps the space parameter on both checkers, stop and report to the manager rather than fall back to a subclass.
- What only one space admits is an overload on `self`, never a second class: scalar `__getitem__` and `__setitem__` (the SIMT path) on global space, and `dot`, `mma`, `map`, `quantize` and `transpose` (the tile steps) on register space. The other space refuses the call by type, and capture refuses it with the existing message.
- The dependency on #num-softmax-nonfinite is gone: it only kept the generated `_ops.py` from being regenerated under this task, and the fluent methods have been written by hand since 2026-11-06.
**Needs.** `frontend/memory.py` (`Tensor`, `Tile`, `QTile`, `Space`, `Vector`, `Matrix`, `Tensor3`, `zeros`, `where`), `frontend/tile.py` and `frontend/tensor.py` (the hand-written classes `Tile` and `Tensor`, with the same operations), `compiler/source.py` `Module.resolve` (reads `Vector|Matrix|Tensor3|Tensor|Const` by name; `Tensor[...]` rank is `len(args) - 1`), the host tensors `CPUTensor` (runtime/runtime.py) and `CUDATensor` (the Apple GPU tensor returns with the Apple GPU backend (Mojo)), `[tool.pyrefly]` and `[tool.ty]` in `pyproject.toml`, tasks `krn-ty` and `krn-pyrefly`. Numerics tasks may edit the fluent docstrings of the same classes at the same time: re-read before each edit and keep their wording.
**Deliver.**
- Spelling probe first, in `/tmp`, against both checkers with the repository configuration. Candidates in order of preference; take the first that passes the corpus below on `ty` and `pyrefly`, and write the result in the `Tensor` docstring: (C) `class Tensor(Generic[T, Shape, Space])` with `Shape` one `tuple[...]` argument and `Space` a defaulted trailing parameter (`Vector[T, N] = Tensor[T, tuple[N]]`, `Tile[T, S] = Tensor[T, S, Registers]`); (B) `Tensor[T, Space, *Shape]`, space second; (A) `Tensor[T, *Shape, Space]` with no default, which Python 3.14 rejects when the default follows a `TypeVarTuple` (verified: `TypeError: Type parameter with a default follows TypeVarTuple`). Use classic invariant `TypeVar`s as the module docstring explains. On scratch classes `ty` rejected a register tensor passed where a global one is declared, for classic and PEP 695 parameters alike, while a bare `pyrefly check file.py` (default `basic` preset) reported nothing for either, so run `pyrefly` with the repository configuration (`[tool.pyrefly]`), never on a file outside it, and trust the result only when the negative corpus fails there.
- Corpus in `tests/typing/tensor_ok.py` (accepted) and `tests/typing/tensor_bad.py` (every line that must be an error ends with a `# error` comment; the harness runs both checkers on each `tests/typing/*_bad.py` file, so later tasks add files, not harness code): passing a register tile where a global `Tensor` parameter is declared is an error; `Vector[f32]`, `Matrix[f16, 4, 8]`, `Tensor3` and `Tile[f32, ...]` annotations accepted; `a @ b` with mismatched inner dimensions is an error. The test `tests/typing/test_tensor_typing.py` runs `ty check` and `pyrefly check` (the executables next to `sys.executable`) on the two files with `subprocess` and asserts the error lines. `pyproject.toml` excludes `tests/typing/*_bad.py` from `[tool.pyrefly] project-excludes` and from `[tool.ty.src] exclude`, so `krn-ty` and `krn-pyrefly` stay green; `shapes_bad.py` of #api-shapes follows the same pattern.
- `Tensor` keeps the union of both (its `Tile` returns becoming register-space `Tensor` returns); the `Tile` class and `frontend/tile.py` are deleted, and `Tile` becomes the alias. `Module.resolve` accepts the chosen spelling and still the old aliases (a `Tile[...]` annotation is not resolved at all today and falls to `unsupported annotation`); a register-space annotation resolves to the tile type, a global one to `TensorType`.
- `CPUTensor` and `CUDATensor` subclass the new `Tensor` with `space=Global`; the Apple GPU tensor does the same when the Apple GPU backend (Mojo) returns.
- `types/tensor.py` holds `Tensor`, `Tile`, `Space`, the aliases and the ops; `frontend/memory.py` keeps only the memory constructors until #module-execution moves them.
**Check.** `T kt/typing/test_tensor_typing.py kt/frontend kt/compiler/test_tile_ops.py` pass; `mb run --env krn krn-ty` and `mb run --env krn krn-pyrefly` report no new diagnostic. Failure case: `tensor_bad.py` line `takes_global(register_tile)` is reported by both checkers; delete the `Space` parameter from the class and the test fails because that error disappears. If the probe or the merge of the two classes exceeds 400 hand-written lines, stop after the typing surface and record the merge as a new task `lang-tensor-ops` instead of leaving the repository half-migrated.

Decision, 2026-11-13 (owner: follow the recommendations; releases and commits are out of scope): the two-class Tile and Tensor design of 2026-11-12 supersedes the 2026-11-06 merge; retired.

#### [~] krn.math and krn.fast.math {#module-math}
Depends: #module-tensor
Refs: 7, 8

**Do.** One operation vocabulary in two precisions: every name of `krn.fast.math` is a name of `krn.math` with the same signature (true today: `set(F.__all__) - set(M.__all__)` is empty, verified), each docstring says precise or approximate, determinism is a separate field, and the duplicates at the root are removed.
**Needs.** `math/__init__.py` (35 exports), `fast/math.py` (15), `frontend/scopes.py` (root `cbrt`, `exp`, `exp10`, `fma`, `leading_zeros`, `log10`, `popcount`, `reverse_bits`, `trunc`, `first_set`), `frontend/memory.py` (`maximum`, `minimum`, `where`), `facts/fast_math.py`. `krn.exp is not krn.math.exp` and the same for `exp10`, `log10` (verified): two definitions of one operation.
**Deliver.**
- Move `exp`, `exp10`, `log10`, `leading_zeros`, `popcount`, `reverse_bits`, `first_set` to `krn.math` (one definition each; delete the `scopes.py` copies), and `maximum`/`minimum`/`where` as `krn.math` overloads for scalars and tiles. Remove them from the root exports. Rewrite imports with the scripted pass of #module-integer (tests/kernels, examples, src).
- A test `tests/fast/test_vocabulary.py`: every `krn.fast.math` name is in `krn.math` with an identical `inspect.signature`, and every docstring of both modules starts with `Precise` or `Approximate` (Proposed wording; the existing first lines are rewritten, not their bodies).
- No change to accuracy facts (owned by the numerics feature).
**Check.** `T kt/fast kt/frontend/test_ops.py kt/test_public_surface.py` pass. `mb run --env krn python -c "import krn; assert not hasattr(krn, 'exp'); import krn.math"` exits 0. Failure case: a name added to `fast/math.py` without a `krn.math` counterpart fails `test_vocabulary`.

Triage, 2026-11-12: partly built. Missing: remove where from the root; Precise or Approximate first word on every krn.math docstring; a string-based vocabulary check.

#### [~] krn.memory krn.groups krn.atomics {#module-execution}
Depends: #module-math
Refs: 7, 8

**Do.** Give movement, collectives and atomic operations one module each, and take the names off the root (no aliases): `krn.memory` (`zeros`, `full`, `arange`, `copy`, `chunks`, `pipelined`, `ring`, `Ring`, `Pending`, `Space`, `Schedule`, `Uniform`, `WarpSpecialized`, `PingPong`, `shared_array`, `local_array`, `constant`, `from_dlpack`, `SupportsDLPack`), `krn.groups` (`block`, `cg`, `cluster`, `grid`, `thread`, `warp`, `Mask`, `sleep`), `krn.atomics` (`atomic`, `AtomicOp`, `Strategy`, `plan`). The root keeps the kernel core: `kernel`, `struct`, `Const`, `AUTO`, `Auto`, `items`, `sum`, `Kernel`, the geometry types, `Vector`, `Matrix`, `Tensor`, `Tile`, `T` and the short number names, `host`, `debug`, `catalog`, `targets`, `math`, `configure` and its settings. Blocked on the owner question Q1 of `language.questions.md`; the recommended answer is applied.
**Needs.** `frontend/groups/` (6 files), `frontend/atomic.py`, `frontend/scopes.py`, `frontend/memory.py`, `frontend/pipeline.py`, `krn/__init__.py` `__all__`, `Module._package_names` (resolves `from krn.groups import warp` through `import_module(module).<name>`, so a moved name still resolves in capture), `compiler/capture.py` (resolves group calls by dotted name `block.sync`, `warp.shfl_xor`: unchanged).
**Deliver.**
- `git mv` the packages and modules, `krn/memory.py` created from the memory constructors still in `frontend/memory.py` and `frontend/scopes.py`; the original files are deleted.
- The scripted import rewrite of #module-integer for each moved name, over `src`, `tests`, `examples`, `tools`; `src/krn/_internals/public_api.py` (from #api-export-list) has the `move` command for it.
- The root `__all__` loses the moved names; `tests/public_api.json` regenerated.
**Check.** `T kt` (the whole device-free suite) has no new failure against the pre-move baseline, `T kt/test_public_surface.py` passes, and `T kt/backends/test_cuda_python.py` still compiles every common unit. Failure case: `from krn import warp` raises `ImportError`; `from krn.groups import warp` works and a kernel using `warp.shfl_xor` still captures.

#### [x] krn.runtime {#module-runtime}
Depends: #module-execution
Refs: 7, 8

**Do.** Keep the `krn.profile` facade, keep `host` as the root spelling of the runtime namespace, and give runtime ownership, `krn.asyncio` and hardware discovery small public contracts.
**Needs.** `runtime/__init__.py` (a docstring, no exports), `runtime/host.py` (the `host` facade; `devices.md` adds `krn.device`), `asyncio/drain.py` (`drain`), `asyncio/slots.py` (`Slot`, `Slots`), `asyncio/window.py` (`window`), `hw/system.py` (`System.detect`), `profile/__init__.py` (31 exports), `runtime/settings.py` (mentions `krn.asyncio.drain`).
**Deliver.**
- `asyncio/__init__.py` (new) exporting `drain`, `window`, `Slots`, `Slot` with `__all__`; the package stops being a namespace package.
- `runtime/__init__.py` docstring names the public contract (`Device`, `Stream`, `Event`, `Graph`, `Launcher`, `Bound`, `Settings`, `System`) and that it is reached as `krn.host`; the module stays implementation otherwise. No second spelling is created.
- `tests/public_api.json` lists `krn.asyncio` and `krn.profile` with their `__all__`; a test asserts `krn.profile.__all__` is unchanged (the facade is kept).
**Check.** `T kt/test_public_surface.py kt/runtime` pass. `mb run --env krn python -c "import krn.asyncio as a; print(sorted(a.__all__))"` prints `['Slot', 'Slots', 'drain', 'window']`. Failure case: removing a name from `profile/__init__.py.__all__` fails the facade test.

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; two readers). Examples: 812:48 (sorted(krn.asyncio.__all__) == ["Slot", "Slots", "drain", "window"], asserted); 812:57-60 (window with depth 2 over eight batches, drain awaited, completed == 8 and peak <= 2, asserted at 60; on apple_m4 the bound bites: peak 2, and an unbounded window would reach 8); 812:61-62 (each output equals 2 x its input, asserted); 815:26, 65, 84 (krn.profile.benchmark imported and called; outputs asserted at 65 and 84); 820:25, 47-55 (krn.profile.Profiler and FeatureUnavailable used; output asserted at 55); 015:35 (host.System.detect(), a failure of the root spelling would exit non-zero; the machine is only logged). Not shown: ACCEPT. The item's three public contracts are each used by at least one example that would fail if the contract broke: the profile facade (815, 820), the host spelling (015, and host.Device across 806 and 811), and krn.asyncio (812). Notes only: Slots and Slot are exported but not exercised (812 says so); the timeout argument of drain is not exercised; 812 on neon peaks at 1, so the depth bound is tested only on apple_m4; 815 and 820 assert outputs, not profiler records; the runtime/__init__ docstring and tests/public_api.json are not examples. Caveat: 812 is the only example importing krn.asyncio, so the asyncio clause rests on one example.

#### [~] krn.linalg krn.quantization krn.unicode {#module-libraries}
Depends: #module-runtime #num-native-partials
Refs: 7, 8

**Do.** Algorithms compose the same frontend, so each family has one home and no second solver API. Done when its three children are done; `krn.nn` is reserved by the third.
**Needs.** `lib/linalg.py` (`cholesky`, `solve_triangular`, `tril_half_diagonal` as tile `Intrinsic`s), the root `from krn.lib import lib, linalg` (the root name `krn.lib` is the module `krn/lib/lib.py`, not the package: reconcile), `data/sparse.py`, `data/sparse_build.py`, `data/formats.py`, `lib/lib_*.py`.
**Deliver.** Nothing of its own.
**Check.** The checks of the children.

##### [x] Linear algebra home {#lang-linalg-home}
Depends: #module-runtime #num-native-partials
Refs: 7, 8

**Do.** One `krn.linalg` package for dense tile algebra and the sparse formats, with `krn.linalg.sparse` and `krn.linalg.sparse_build` as submodules; solvers and contour algorithms are added there by their features and not elsewhere.
**Needs.** `lib/linalg.py` (3 functions), `data/sparse.py`, `data/sparse_build.py` (imported by `lib/lib_ours.py`, `lib_host.py`, `lib_cusparse.py`, `lib_accelerate.py`, `lib/lib.py` L43, `tests/frontend/test_generics.py`, `examples/working/sparse/formats/01_sparse.py`), `tests/kernels/designs/cholesky_autograd.py`, `lib/autodiff.py`.
**Deliver.** `git mv` to `krn/linalg/__init__.py`, `sparse.py`, `sparse_build.py`; root `linalg` becomes `krn.linalg`, the root `lib` keeps meaning the vendor dispatch module (`lib.matmul`) and gains a docstring line saying so; imports rewritten by the scripted pass; `krn.data` keeps `formats` for #lang-quantization-home.
**Check.** `T kt/frontend/test_generics.py kt/lib kt/test_public_surface.py` pass. `mb run --env krn python -c "from krn.linalg import cholesky; from krn.linalg.sparse import spmv_vector"` exits 0. Failure case: `import krn.data.sparse` raises `ModuleNotFoundError`.

##### [x] Block formats home {#lang-quantization-home}
Depends: #lang-linalg-home
Refs: 7, 8

**Do.** Move the block-scaled number formats and their tile types to `krn.quantization`, and drop the root `formats` namespace.
**Needs.** `data/formats.py` (`BlockFormat`, `FloatFormat`, `IntFormat`, `NVFP4`, `MXFP8`, `Special`), its importers `compiler/narrow.py`, the NVVM printer, `facts/targets.py`, `frontend/memory.py`, `frontend/precision.py`, and `QMatrix`/`QTile` in `frontend/memory.py`.
**Deliver.** `src/krn/quantization.py` (formats plus `QMatrix`, `QTile`); importers rewritten; root `formats` removed; the docstring of the module names the quantization milestone as the owner of codecs and keeps fixed-function hardware adapters out of it (Proposed sentence).
**Check.** `mb run --env krn python -m pytest krn/krn.py/tests/integration/test_narrow_formats.py -q -p no:cacheprovider` passes; `mb run --env krn python -c "from krn.quantization import NVFP4, QMatrix"` exits 0; `krn.formats` raises `AttributeError`.

Verdict, 2026-11-13: Re-run by the manager 2026-11-13: test_narrow_formats.py passes, `from krn.quantization import NVFP4, QMatrix` exits 0, `krn.formats` raises AttributeError. QMatrix is defined in krn.frontend.memory and re-exported by krn.quantization. Accepted.

##### [!] Reserved modules {#lang-reserved-modules}
Depends: #lang-quantization-home
Refs: 7, 8

**Do.** Reserve `krn.unicode` (text milestone) and `krn.nn` (neural milestone) so that nothing else claims the names, without creating empty modules that would count as supported API.
**Needs.** `tests/public_api.json`, `src/krn/_internals/public_api.py` (#api-export-list), `data/strings.py`, the owning features `#text` (`roadmap/09-text/text.md`, "krn.unicode and krn.data") and `#nn-heads` (`roadmap/12-neural-media/nn-heads.md`, "krn.nn heads").
**Deliver.** A `reserved` section in the manifest: `{"krn.unicode": {"owner": "text"}, "krn.nn": {"owner": "nn-heads"}}`; a test that `importlib.util.find_spec("krn.unicode")` and `("krn.nn")` are `None` until the owner removes the entry in the same change that creates the module, and that no manifest module defines a public name starting with `unicode_` or `nn_`.
**Check.** `T kt/test_public_surface.py -k reserved` passes. Failure case: creating `src/krn/nn.py` without removing the reservation fails the test with the owner id in the message.

#### [~] Retrieval and serving {#module-extensions}
Depends: #lang-reserved-modules
Refs: 7, 8

**Do.** Keep retrieval and serving adapters out of the core import, and record the narrow compiler/runtime contract that later Rust and JavaScript bindings reuse.
**Needs.** `pyproject.toml` (`dependencies`, optional extras), `__init__.py`, the module docstring of `runtime/api.py` (the backend contract).
**Deliver.**
- `tests/test_project_scope.py::test_import_krn_stays_light`: after `python -c "import krn"` in a fresh interpreter, none of `torch`, `jax`, `faiss`, `fastapi`, `uvicorn`, `grpc` is in `sys.modules`, and `pyproject.toml` `dependencies` lists none of them.
- The reserved package names `krn-search` and `krn-serve` (Proposed) in the manifest `reserved` section with `kind: "package"`.
- The contract sentence in the docstring of `runtime/api.py`: a binding needs `capture` to the printed IR text, the launch descriptor of `Launcher`, and nothing from `krn.frontend`.
**Check.** `T kt/test_project_scope.py -k light` passes. Failure case: adding `import torch` at the top of `lib/autodiff.py` fails it with the module name.

#### [~] krn._internals {#module-internals}
Depends: #api-exports
Refs: 7, 8

**Do.** State the privacy rule in code and enforce it: private implementation is the packages listed in one constant, public docs never teach it, and a manifest name is never defined in it. Move the Unicode tables as the first private helper.
**Needs.** `_internals/__init__.py` (a docstring), `_internals/compat/`, `_internals/records/`, `data/unicode_tables.py` (generated by `src/krn/data/_unicode_codegen.py`, used by `data/strings.py`), `tests/test_public_surface.py` (`PRIVATE = "_internals"`, `PUBLIC_MODULES`, `test_public_name_is_defined_outside_internals`).
**Deliver.**
- `_internals/__init__.py`: the rule and the list `PRIVATE_PACKAGES = ("krn._internals", "krn.compiler", "krn.cache", "krn.hw", "krn.emulator", "krn.dispatch", "krn.diagnostics")` (Proposed); the packages other than `_internals` move into it later in #lang-internals-move.
- `git mv src/krn/data/unicode_tables.py src/krn/_internals/unicode_tables.py`; `src/krn/data/_unicode_codegen.py` writes there; `data/strings.py` imports it.
- `tests/test_public_surface.py`: `PRIVATE_PACKAGES` imported from there; the name-definition test uses it (a manifest name defined under any private package is a failure, with the exceptions listed in `DEFINED_PRIVATE_FOR_NOW`, which #lang-public-definitions and #lang-debug-module empty).
**Check.** `T kt/test_public_surface.py kt/data/test_strings.py` pass. `mb run --env krn python krn/krn.py/src/krn/data/_unicode_codegen.py --check` exits 0 against the new `OUTPUT` path (the constant in the tool is updated). Failure case: `import krn.data.unicode_tables` raises `ModuleNotFoundError`.

#### [~] Move private packages {#lang-internals-move}
Depends: #api-client-check
Refs: 7, 8

**Do.** Physically move the private packages named by #module-internals into `krn/_internals/`, so the folder name says what the manifest says. Run this last: it renames the files every other task edits, so the manager schedules it only when no compiler, runtime or hardware task is open. Nothing depends on it.
**Needs.** `PRIVATE_PACKAGES` from #module-internals; `rg -c 'krn\.compiler|krn\.cache|krn\.hw|krn\.emulator|krn\.dispatch|krn\.diagnostics' krn/krn.py/src krn/krn.py/tests krn/krn.py/tools` for the size of the rewrite.
**Deliver.** `git mv` of the six packages under `_internals/`; one scripted import rewrite over `src`, `tests`, `tools`, `examples` (no example may name them: #api-client-check already guarantees it); `pyproject.toml` coverage and `[tool.pyrefly]`/`[tool.ty]` paths; `krn.compiler.api` becomes `krn._internals.compiler.api`, a private aggregator that tests use and examples never do.
**Check.** `T kt` has no new failure against the pre-move baseline; `mb run --env krn krn-ty` and `krn-pyrefly` clean; `rg -n 'from krn\.compiler|import krn\.compiler' krn/krn.py/src krn/krn.py/tests krn/krn.py/examples` prints nothing. Failure case: `import krn.compiler` raises `ModuleNotFoundError`.

### [~] Remove failing exports {#api-exports}
Depends: #api-dlpack-honesty #config-flat
Refs: 7, 8

**Do.** Build `requires`, `chunks` and `full`, withhold `intrinsic`, and leave an explicit task for each withheld name; no sketch imports as working API. Measured: `@requires(Feature.X)` on a kernel captures (the refusal text is right) but the decorator itself raises `NotImplementedError` when the kernel file is imported on the host; `chunks` and `full` raise on the host and are not captured (`unsupported call full(...)`, `only for name in range(...) ... loops are supported`); `intrinsic` raises on import and `Intrinsic.lower` is a sketch.
**Needs.** `frontend/kernel.py` (`requires`, `intrinsic`, `Intrinsic`, `ptx`, `amdgcn`, the Apple GPU escape), `frontend/memory.py` (`chunks`, `full`), `compiler/capture.py` (`Builder.require` reads the decorator AST; `Builder.pipelined`; `Builder.call_zeros` returning `Zeros(TileType(dtype, shape))`; `stmt_For` dispatches on `getattr(self.module.sketch(loop.func), "__name__", None)`), `compiler/ir.py` `Zeros`, the NVVM printer's `Zeros` lowering, `emulator/emulate.py` `val_Zeros`, the classification table from #api-stub-honesty.
**Deliver.**
- `requires` returns the function or `Kernel` unchanged (capture already reads the AST), so importing a kernel file on a host that lacks the feature succeeds and the launch or capture refuses with the existing "target X lacks F; targets that have all: [...]" text.
- `chunks(extent, tile)`: `stmt_For` dispatches `chunks` to `Builder.pipelined` with stages and schedule not accepted (extra arguments raise `CaptureError("chunks takes extent and tile; pipelined takes stages and schedule")`); it emits `For(pipelined=False)`. `full(dtype, value, *extent)`: `Builder.call_full` mirrors `call_zeros`; `Zeros` gains `value: float = 0.0` (the only `ir.py` edit of this feature), the NVVM printer's `Zeros` lowering and `val_Zeros` use it, and `-0.0` keeps its sign.
- Withheld: `intrinsic`, `Intrinsic`, `ptx`, `amdgcn` and the Apple GPU escape (every one of them that #api-stub-honesty classifies as a placeholder) move out of `frontend/kernel.py` into `src/krn/_internals/escape.py`, unexported, and leave the root `__all__` in the same change, so nothing importable raises. #api-escape owns bringing them back.
**Check.** `T kt/frontend/test_exports.py kt/frontend/test_iteration.py kt/compiler/test_target_errors.py kt/test_public_surface.py` pass (`test_exports.py` is new and holds these rows): `full(f32, 2.5, 4, 4)` stored to a tile gives 2.5 on the CPU backend, `full(f32, -0.0, 2, 2)` keeps the sign bit, `for cs in chunks(10, 4)` visits three slices of width 4 whose last one masks its two tail lanes (static shapes; decision 2026-11-13), `import` of a file with `@requires(Feature.BULK_COPY)` succeeds on the Mac and `capture(..., target=avx512)` raises `target cpu lacks BULK_COPY`. Failure case: `from krn import intrinsic` raises `ImportError`.

State, 2026-11-13: `tests/integration/test_exports.py` passes (13 cases, both Mac devices): `chunks`, `full`, `requires`; `intrinsic` stays withheld under #api-escape.

### [~] Set module boundaries {#api-modules}
Refs: 7, 8

**Do.** Resolve the public home of every compiler, facts, lib and runtime name that users meet, keep the rest private, make `krn.debug` importable, and give every public module a summary and an executable example. Done when its two children are done.
**Needs.** `compiler/api.py` (exports `Arithmetic`, `CPUDevice`..., `capture`, `emit`, `inspect_kernel`, `Kernel`, `Unit`, `build`), `facts/` (public as the root names `targets` and `catalog`), `lib/` (`lib`, `linalg`, `autodiff`), `runtime/` (`host`), `tests/test_public_surface.py` (`PUBLIC_MODULES` lists `krn.compiler.api` today).
**Deliver.** The table in the children: `compiler` private (window: `krn.debug`), `facts` public only as `krn.targets` and `krn.catalog`, `lib` public as `krn.lib` (dispatch) and `krn.linalg`, `runtime` public only as `krn.host`.
**Check.** The checks of the children.

#### [x] Public debug module {#lang-debug-module}
Depends: #module-extensions
Refs: 7, 8

**Do.** Make `krn.debug` a real module that defines the inspection window, so the seven examples that import `capture`, `emit` or `inspect_kernel` from `krn.compiler.api` use a public path, and `import krn.debug` works.
**Needs.** `compiler/debug.py` (`Debug`, `Artifact`, `Explanation`, `Inspection`, `Snapshot`, `attach`, `install`, `record`, `Location`, `Debugger`, `CUDAGdb`, `ComputeSanitizer`, the Apple GPU debug hook (`MetalValidation`, deferred with the Apple GPU backend (Mojo)), `Pdb`), its importers: `frontend/kernel.py`, `runtime/api.py`, `runtime/settings.py`, `compiler/heuristics.py`, `compiler/artifacts.py`, `__init__.py`, and tests `compiler/test_debug.py`, `compiler/test_cuda_gdb.py`, `compiler/test_target_errors.py`; `compiler/api.py` (`capture`, `emit`, `inspect_kernel`); the examples `m1_contracts/diagnostics/04_compile_errors.py`, `m1_contracts/language/07_python_in_kernels.py`, `m2_primitives/diagnostics/04_print_assert_bounds.py`, `m2_primitives/collectives/03_block_reduction.py`, `06_warp_shuffles.py`, `07_cooperative_groups.py`, `m3_profiling/artifacts/03_line_info_artifacts.py`, and `m3_profiling/debugging/02_agent_breakpoints.py` (sets `PYTHONBREAKPOINT=krn.compiler.debug.record`). The debugging feature (#debugging) later grows the content.
**Deliver.**
- `git mv src/krn/compiler/debug.py src/krn/debug.py`; all importers rewritten; `krn.debug` stays in the root namespace as the module, and `Debug` leaves the root (reachable as `krn.debug.Debug`). `PYTHONBREAKPOINT` string and the `emulate.py` docstring read `krn.debug.record`.
- In `krn/debug.py`, three functions defined there (not re-exported): `capture(path, name, *, consts=None, dtypes=None, target=None)`, `emit(kernel, target)` and `inspect_kernel(...)`, each a three-line delegate to the compiler with the same signature and a docstring; they return the compiler's `Kernel`, `Unit` and `Inspection` typed through `TYPE_CHECKING` imports.
- The eight example files import from `krn.debug`; `DEFINED_PRIVATE_FOR_NOW` loses `Debug`.
**Check.** `T kt/compiler/test_debug.py kt/compiler/test_target_errors.py kt/test_public_surface.py` pass; `mb run --env krn python -c "import krn.debug; from krn.debug import Pdb, capture, emit, inspect_kernel"` exits 0; run each of the eight examples from the projects root with `mb proc timeout 170 mb run --env krn env KRN_TARGET=avx512 python <path>` and each exits 0 (the paths read `examples/working/contracts/...` after #tooling-example-folders). Failure case: `import krn.compiler.debug` raises `ModuleNotFoundError`, and `rg -n 'krn\.compiler\.debug' krn/krn.py -g '*.py'` prints nothing.

#### [~] Summaries and examples {#lang-module-summaries}
Depends: #lang-debug-module
Refs: 7, 8

**Do.** Every module of the manifest has a one-line summary and a runnable example that imports it, recorded in the manifest, so the documentation is generated from the same table.
**Needs.** `tests/public_api.json`, `src/krn/_internals/public_api.py`, `examples/`, `src/krn/_internals/spec/build.py` `DOCUMENTED_MODULES` (`krn.math`, `krn.fast.math`, `krn.lang.nv`, `krn.errors`, `krn.emulate`).
**Deliver.** In the manifest, per module: `summary` (the first line of the module docstring, copied by the tool) and `example` (a path under `examples/`, authored in a table `EXAMPLES = {module: path}` inside `src/krn/_internals/public_api.py` that `write` merges, so regenerating never drops it); module docstrings added where missing; `DOCUMENTED_MODULES` in `src/krn/_internals/spec/build.py` read from the manifest instead of a literal; one small example file for each module with no example yet, named after its module and following the header of the existing examples (`Milestone:`, `Topics:`, `Needs:`). Pages in `../krn.dev` are updated by the manager.
**Check.** `T kt/test_public_surface.py kt/spec` pass; the new test asserts every manifest module has a non-empty `summary`, an existing `example` file whose AST imports that module, and that file exits 0 when run. Failure case: removing a docstring fails the test naming the module.

### [~] Unify array meaning {#api-arrays}
Refs: 8, 40

**Do.** Specify dtype, logical shape, strides and layout, address space, aliasing, mutability and ownership of an array once, enforce each clause at the launch boundary, and test it on every backend. Done when its five children are done.
**Needs.** The children; `#layout-descriptor`, `#layout-aliasing`, `#layout-copy-policy` (layouts) for byte strides and views.
**Deliver.** Nothing of its own.
**Check.** The checks of the children.

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; all 105 examples exit 0 on apple_m4 and neon). Examples: 300_diagnostics_render_a_useful_failure.py:87-104 (launch with an f64 array for `out` and a rank-2 array for `x` refused on the host with TypeError naming the argument, asserted at 100 and 101); 105_language_write_elementwise_array_kernels.py:79-85 (length-4 array for `Vector[T.f32, Literal[3]]`, TypeError "`x` must have extent 3" asserted at 82); 196_language_read_packed_fp4_codes.py:44-53 (a store into the packed read-only parameter refused by name, asserted by the raise at 53). Not shown by an example: Accepting the dtype, rank, length and read-only clauses. Mutability and aliasing rows are xfail in the item's own test; no example asserts them (see api-views). The item's wording check "TypeError containing f32" is not asserted: 300 asserts the argument name instead.

#### [~] Array contract {#lang-array-contract}
Depends: #module-tensor
Refs: 8, 40

**Do.** Write the array contract in the `Tensor` docstring as a seven-line table and give each line a test that names where it is enforced, so a clause without enforcement is visible.
**Needs.** `types/tensor.py` (from #module-tensor), `runtime/validate.py` (the one check of C-contiguity, dtype and rank: `` `x` must be a C-contiguous f32 array of rank 1, got float32 (8,) ``), `runtime/runtime.py` `cpu_extent`, `CPUTensor`. Measured on the CPU target: a non-contiguous view, a rank-4 array for a `Vector`, a float64 array for an f32 parameter and a list are refused with `TypeError`; a read-only numpy array is accepted as a written argument; one buffer passed as both input and output is accepted (both verified).
**Deliver.** The table (Proposed wording): dtype fixed at creation and checked at launch; logical shape a tuple of non-negative ints with rank at most 3 for scalar indexing; contiguous C order only until #layout-descriptor lands (`api-views`); address space `Global` for host handles, `Registers` for tiles, `Shared` through `shared_array`; aliasing rejected between a written and any other argument (`api-views`); mutability: an argument that a kernel stores to must be writable; ownership: a host handle owns its storage until the launches that use it complete (M5 owns the lifetime contract, #return-lifetime). `tests/frontend/test_array_meaning.py` (new): one parametrized row per clause with the backend lanes `cpu` and `cuda`, using device tensors (`device.to_device`) so the same rows run on every backend; rows for the clauses that #api-views implements are `xfail(strict=True)` until it lands and then flip.
**Check.** `T kt/frontend/test_array_meaning.py` shows the dtype, rank and contiguity rows passing and the mutability and aliasing rows as strict xfails; the CUDA lane runs on silo, and the Apple GPU lane joins with the Apple GPU backend (Mojo). Failure case: a float64 device tensor for an f32 parameter raises `TypeError` containing `f32` on every backend with the same wording.

#### [~] Shape checking {#api-shapes}
Depends: #lang-array-contract
Refs: 8, 40

**Do.** Test fixed, dynamic and variadic dimensions with both type checkers, keep the `Vector`/`Matrix` aliases, and write down what static typing cannot prove. The earlier `Tensor[T.f32, ("n",)]` notation was illustrative: accept no symbolic-shape syntax until both type checkers and capture agree.
**Needs.** `types/tensor.py`, `tests/typing/` (created by #module-tensor), `tests/frontend/test_generics.py`, `pyproject.toml` checker configuration, `compiler/source.py` `Module.resolve`.
**Deliver.**
- `tests/typing/shapes_ok.py` and `shapes_bad.py`, checked by the harness of #module-tensor: a fixed dimension (`Matrix[f16, 4, 8] @ Matrix[f16, 8, 2]` accepted, `... @ Matrix[f16, 4, 2]` rejected), a dynamic one (`int` axes accept any extent), a variadic elementwise operation (broadcast stays legal), and `Tensor[f32, ("n",)]` rejected by both checkers and by `Module.resolve` with `CaptureError("symbolic shapes are not supported: use int or a Literal")` (Proposed text).
- The docstring section "What types cannot prove": a `Literal` extent is a promise the launcher checks at run time (`TypeError` naming the argument and the extent), runtime values are never checked statically, and a kernel that is correct for `int` axes may still fail on zero-length input (#outputs owns zero-work results).
**Check.** `T kt/typing/test_tensor_typing.py kt/frontend/test_generics.py` pass; the new cases pass on `ty` and `pyrefly`. Failure case: the symbolic-shape annotation produces the explained `CaptureError`, and a launch with a (5, 8) array for `Matrix[f16, 4, 8]` raises `TypeError` mentioning `4`.

#### [~] View cases {#api-views}
Depends: #lang-array-contract #num-layout-scope
Refs: 8, 40

**Do.** Validate contiguous ownership, mutability and aliasing in one place at launch, and reject unsupported strides with the reason, leaving positive-strided execution and no-copy evidence to M2.
**Needs.** `runtime/validate.py` (the one validator for every backend; the earlier per-backend copies carried three messages), `runtime/runtime.py` `tensor_extents`, `accesses`, `dependencies` and `compiler/heuristics.py` `Extent(low, high, write)` (byte-range overlap already computed for graphs; each backend has `extent(argument, write) -> Extent`: `cpu_extent` behind `SourceLauncher.extent` L648 and the cuda-python backend's own, which also raise the `expected a ... tensor` `TypeError`), `#layout-aliasing`, `#layout-copy-policy`.
**Deliver.**
- `runtime/validate.py` (new): `check_array(name, array, expected: TensorType, *, write: bool) -> None` raising `TypeError` with one wording, e.g. `` `x` must be a C-contiguous f32 array of rank 1, got float32 (4,) with strides (8,); strided views are planned for M2 `` (the strides are named, which today's message hides), and read-only storage for a `write=True` argument: `` `out` is read-only but the kernel stores to it ``; `check_aliases(arguments, written)` using `Extent` overlap: a written argument that overlaps another argument raises `TypeError("`out` overlaps `x`: pass the array once and read and write it through one parameter")` (Proposed; the recommended answer of owner question Q2 is applied).
- The CPU backend and the cuda-python backend call the shared functions at their validation sites and keep no private copy.
- Rows in `tests/frontend/test_array_meaning.py` flip from xfail to pass.
**Check.** `T kt/runtime/test_launch_validation.py kt/frontend/test_array_meaning.py kt/runtime` pass (new file: a parametrized table of bad arguments crossed with the backend lanes, the same text on each); `mb run --env krn krn-test` has no new failure (callers that alias are fixed, not exempted). Failure cases, with a one-line copy kernel `copy_vector(x, out)`: `copy_vector(buf, buf)` raises the aliasing `TypeError`; `copy_vector(a[::2], out)` raises the stride `TypeError`; a read-only array as `out` raises the read-only `TypeError`.

#### [~] Data launchers {#api-launchers}
Depends: #api-views
Refs: 8, 40

**Do.** Freeze the common launcher shape, ownership and error contracts in M1, retaining the existing adapters while the string and sparse implementations arrive in M6 and M7. `device.launcher` stays the lower-level path, and ordinary calls and typed device selectors go through the same validated launch plan.
**Needs.** `runtime/api.py` (`Launcher`, `Bound`, `Configured`, `Graph`, `Device.launcher`), `runtime/runtime.py` `SourceLauncher` (`ordered`, `captured`, `plan`) and `CPULauncher`, `frontend/kernel.py` `Kernel.__call__`, `explain` and `__getitem__`, `runtime/validate.py` (#api-views). #launch-shorthand-contract (runtime) depends on this task.
**Deliver.**
- `tests/runtime/test_launcher_contract.py` (new): the five routes `k(x, out)`, `k(x, out, launch=Items(n))`, `device.launcher(k)(x, out)`, `launcher.bind(x, out)()` and `launcher.submit(x, out)` are run with the same good arguments and the same table of bad ones (wrong arity, wrong dtype, wrong rank, strided, aliased, read-only, device mismatch); every route raises the same exception type with the same message for the same defect, and every route that succeeds gives the same bytes. The lanes are `cpu` and `cuda`.
- `SourceLauncher` is the one place where `ordered` and `plan` validate; any route that skips it (found by the table) is fixed to call it.
- A short "Launch contract" section in the `Launcher` docstring: shape (positional arguments in parameter order, `launch=` optional), ownership (arguments must outlive the returned event), errors (`TypeError` for argument defects, `CaptureError` for kernel defects, `TargetError` for target defects).
**Check.** `T kt/runtime/test_launcher_contract.py` passes on the CPU lane and on the CUDA lane on silo; the Apple GPU lane joins with the Apple GPU backend (Mojo). Failure case: a route that bypasses `plan` makes one table row disagree with the others, and the test names the route and the row.

#### [~] Logical storage types {#api-packed}
Depends: #layout-packed-contract #layout-packed-writes #layout-packed-admission #module-floating #api-views
Refs: 8, 40, 199, 150

**Do.** Carry packed and narrow dtype metadata through host upload, device arguments and result conversion (the largest task of the arrays lane: do the CPU tensor and the emulator first, then CUDA, each its own commit; the Apple GPU follows with the Apple GPU backend (Mojo)), so `uint32` storage alone never stands for a packed logical type. Measured: `device.empty(T.i8x4, 8)` is a tensor whose `dtype` is `uint[32]`, and `device.empty(T.u4, 8)` raises `has no host representation`.
**Needs.** `runtime/runtime.py` (`CPUTensor`, `numpy_dtype`, `_kind`, `_dtypes`, `DTYPES`), the cuda-python backend's tensors, `emulator/emulate.py` `NUMPY_DTYPES` (maps narrow formats to uint8 and packed words to uint32), `compiler/narrow.py` `FORMATS`, `#layout-packed-contract` (storage-unit width, logical bits, lane offset, order), `#layout-packed-admission` (contiguous buffers first).
**Deliver.**
- A frozen `Storage` record in `runtime/validate.py` (`logical: Dtype`, `unit: Dtype`, `count: int`) that every tensor type exposes as `.storage`; `.dtype` reports the logical type (`i8x4`, `u4`, `f4e2m1`), `.array` and `to_host` report the storage unit, and `to_device(np_array, as_=T.u4)` (Proposed spelling) is the one way to declare a packed upload. `_kind` and `_dtypes` read `.storage.logical`, so compile and cache keys distinguish `i8x4` from `u32`.
- Odd logical lengths round the storage up and keep the logical length (`#layout-packed-cases` checks the decoder).
- The explained errors of #module-floating for types without a host representation.
**Check.** `T kt/runtime kt/frontend/test_array_meaning.py kt/compiler/test_packed.py` pass; new rows: `device.to_device(np.zeros(4, np.uint8), as_=T.u4).dtype is T.u4` with 8 logical elements, `device.empty(T.i8x4, 8).dtype is T.i8x4` and `.array.dtype == uint32`, a kernel typed `Vector[T.u32]` refuses a `Vector[T.i8x4]` argument with both names in the message. CUDA rows as in #lang-array-contract. Failure case: passing the `u32` view of a packed tensor to a kernel typed for `u4` raises the dtype `TypeError`.

### [~] Complete useful Python gradually {#api-vocabulary}
Refs: 7, 8

**Do.** Each construct gets capture, lowering, an independent oracle and a runnable example, not just parser acceptance. Done when its children are done.
**Needs.** The children; the oracle pattern of `tests/frontend/test_iteration.py` (a `Case` table run on the CPU backend and CUDA, with expected values computed by plain Python or numpy, never by the emulator alone: the emulator shares capture and cannot judge it).
**Deliver.** Nothing of its own; the example is #lang-vocabulary-example.
**Check.** The checks of the children.

#### [~] Control flow {#api-control}
Refs: 7, 8

**Do.** Finish loop `else`, correct `break` and `continue`, short-circuit evaluation and pattern matching, and audit helper evaluation and loop-condition recomputation. Done when its children are done.
**Needs.** `compiler/capture.py` `stmt_For` (L3367), `stmt_While` (L3285), `stmt_Match` (L3221), `visit_BoolOp` (L1409); `emulator/emulate.py` (translates the IR to Python, so it inherits every capture decision).
**Deliver.** Nothing of its own.
**Check.** The checks of the children.

##### [~] Loop conditions {#control-condition}
Depends: #tooling-hosts
Refs: 7, 8

**Do.** Evaluate a runtime `range` bound once, at loop entry, as Python does, and lock that a `while` test is recomputed on every pass; this task also creates the control-flow oracle that the later control tasks extend. Measured bug: `n = x[i]; for j in range(n): n = u32(1); out[i] += 1` counts 1 where Python counts 3, because the emitted loop test `j < n` re-reads `n` on each pass (the same for a bound read from memory and for `range(n + 1)`); only the `reversed`/negative-step path snapshots its bound.
**Needs.** `compiler/capture.py` `stmt_For` (the plain-range tail builds `For(var, lo, hi, step, ...)` from `range_bounds`), `Builder.hold` (L3488, assigns an `Expr` to a fresh local and returns its AST name; the strided path already uses it), `stmt_While` (the `while_test` flag re-evaluates a test whose call expands into statements), `tests/kernels/vocabulary.py` `bound_snapshot`, `tests/frontend/test_iteration.py` (`Case`, `test_emulator`, `test_card`), `tests/conftest.py` `build_kernel`, `tests/helpers/devices.py` (`fresh`, `CUDARun`), `tests/helpers/units.py` `COMMON` (compiled by the cuda-python backend tests).
**Deliver.**
- In `stmt_For`, a non-`Const` `hi` is held in a hidden local before the `For` (`hi = self.expr(self.hold(hi, node, "_stop"))`), so every backend and the emulator count once.
- `tests/kernels/control.py` (new) with kernels `bound_local`, `bound_memory`, `bound_expression`, `while_plain`, `while_call_test` (a helper that increments a counter in memory and returns `counter < 3`).
- `tests/frontend/test_control_flow.py` (new): `Case(name, inputs, expected)` where `expected` comes from a plain-Python `reference_<name>` function in the same file; lanes `test_emulator` and `test_card` (`CUDARun`). Case names carry the keyword of their task (`bound_`, `exits_`, `else_`, `short_`, `match_`, `runtime_match_`) so the `-k` selectors of the later tasks pick them.
- `tests/helpers/units.py`: a `CONTROL` tuple of `("control", name, None)` entries (the file stem under `tests/kernels` and the kernel name, as `COMMON` spells them) appended to `COMMON`, so the cuda-python compile tests cover them.
**Check.** `T kt/frontend/test_control_flow.py` passes: `bound_local` with `x = [3, 3, 3, 3]` gives `[3, 3, 3, 3]` (was `[1, 1, 1, 1]`), `while_call_test` gives `[3, 3, 3, 3]`; `T kt/backends/test_cuda_python.py -k control` compiles the new units; `T kt/compiler kt/frontend` has no new failure (the held bound changes the IR of loops whose bound is not constant, so a test that pins a `For.hi` shows here and is updated); CUDA on silo with `-k "control and cuda"`. Failure case: remove the `hold` and `bound_local` fails on the CPU backend with `[1, 1, 1, 1]`.

##### [x] Loop exits {#control-break}
Depends: #control-condition
Refs: 7, 8

**Do.** Implement `break` and `continue` with Python meaning for the innermost loop, on every backend and the emulator, by rewriting them into flag assignments and guards before capture (Proposed design: no new IR node, so no backend, printer or validity change, and a `continue` can never skip the grid-stride advance of `items` or the end-of-body test recomputation of `while`).
**Needs.** `compiler/capture.py` `stmt_For`, `stmt_While`, `Builder.items` (builds `While(i < n, body + advance)` and `strided()` in the NVVM printer recognizes it for the unroll hint only), `Builder.stride_loop` (rewrites `reversed`, negative steps and `zip` into a synthetic plain `range` loop, so it needs no code), `Builder.synthetic`, `Builder.hold`, `Builder.declare`, the `enumerate` branch of `stmt_For` (synthesizes `[index = counter, *body, counter += 1]`). Today both statements fail with the generic `unsupported construct Break: break`.
**Deliver.**
- `compiler/exits.py` (new, about 80 lines): `rewrite(body, skip, stop) -> list[ast.stmt]` turns `continue` into `skip = True`, `break` into `stop = True; skip = True`, and wraps every statement after one in its block with `if not skip:`; it descends into `if` and `match` but never into a nested loop (a nested loop's own statements belong to it and are rewritten when it is captured).
- Hooks: `stmt_For`/`stmt_While` call `rewrite` when the body contains a `break` or `continue` of this loop; the body starts with `skip = False`; with a `break`, `stop` is declared and set false before the loop and the loop continues only `while not stop and <test>`: a `while` loop gets `not stop and cond` (the existing short-circuit and `while_test` machinery handle a test that expands into statements), a `range` loop becomes the equivalent `while` over a held counter whose increment is guarded by `if not stop`, and `Builder.items` gets `cond = i < n and not stop` (the unroll hint is not printed for such a loop). The `enumerate` branch moves `counter += 1` to the top of its synthetic body, before the user statements.
- Supported loops: `range` with a constant positive or negative step, `reversed`, `zip` of ranges, `enumerate` over those, `items` and `while` for both statements; register-sequence loops (unrolled) and loops over generators accept `continue` (guards only) and refuse `break`; `pipelined`/`chunks` loops refuse both. Each refusal is a `CaptureError` at the statement: `` `break` is not supported in a loop over a generator (its body is expanded at each `yield`); loop with `range` and index the data ``.
- `break` or `continue` outside a loop is refused as Python does: `` `break` outside a loop ``.
- Rows in `tests/frontend/test_control_flow.py`: early exit with a running sum, `continue` skipping odd values in `range`, `items` and `while`, nested loops where the inner `break` leaves the outer loop running, `break` inside `if`/`else`, `continue` in an `enumerate` loop (the counter still advances), a `while` whose test calls a helper and a `continue`, a `for ... in generator` with `continue`. Expected values from plain-Python reference functions.
**Check.** `T kt/frontend/test_control_flow.py -k exits` passes on the CPU backend; the new kernels join `CONTROL` so `T kt/backends/test_cuda_python.py -k control` compiles them; CUDA rows as in #control-condition. Failure cases: `break` in a loop over a generator raises the message above; `break` at kernel top level raises `` `break` outside a loop ``.

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; two readers). Examples: 141:91-101 first_hit, `break` in a range loop with for-else, asserted at 198 against the Python first hit (a dropped break gives 99 on every hit); 141:103-112 sum_even, `continue`, asserted at 204 (the odd lanes would add 9 to the 6); 141:114-123 until_negative, `break` in a nested range loop, asserted at 210 == [2, 2] (a dropped break gives 3); 141:77-87 while_break, asserted at 190 == [2, 2] (a dropped break gives 80); 146:96-105 generator_continue admitted, asserted at 189 == 3; 146:107-116 generator_break refused, message `` `break` is not supported in a loop over a generator `` checked by refused() at 192-199; 140:64-75 first_hit with `continue` at 69-70 and `break` at 73, asserted at 129-131 against the Python first hit. Not shown: ACCEPT. Three distinct examples exercise break and continue and pass. Do clauses no example shows: `continue` in an `enumerate` loop; register-sequence loops accepting `continue` and refusing `break`; pipelined and chunks loops refusing both statements; `break` outside a loop (the writer notes it cannot reach capture); CUDA rows.

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; two readers). Examples: 141_language_loop_bounds_exits_and_short_circuits.py:66-73 with 185, 190 (while-else runs when the test ends the loop, [100, 100]); 141:77-87 with 186, 190 (while-break skips the else, [2, 2]); 141:125-132 with 214-215 (zero-trip for-else gives 99); 141:91-99 with 196-198 (for-else with break, want built in Python); 140_language_match_break_and_guards_in_kernels.py:65-75 with 128-130 (for-else with break; no-hit lanes give 99; both devices) Not shown: Two qualifying examples exercise while-else, while-break, for-else with and without break, and the zero-trip else. Shown only in part: `for ... else` on `items(n)` refused with the item's message (the Check's failure case), else on generator and unrolled-sequence loops, and the `orelse` review of every statement handler.

##### [x] Loop else {#control-loop-else}
Depends: #control-break
Refs: 7, 8

**Do.** Implement loop `else` with Python's meaning: the `else` body runs when the loop ends without `break`, including a loop that runs zero times. Measured: `for ... else` is refused (`for ... else is not supported in a kernel`), but `while ... else` is accepted and the `else` body is silently dropped (a kernel that stores in the `else` leaves the output untouched), which is the worst of the two.
**Needs.** `compiler/capture.py` `stmt_For` (`if node.orelse: raise`), `stmt_While` (ignores `node.orelse`), `Builder.items` (refuses `orelse`), `compiler/exits.py` (#control-break; the `stop` flag it declares).
**Deliver.**
- A loop whose body has a `break` of this loop gets `if not stop:` followed by the `else` body after the loop; a loop without a `break` appends the `else` body after the loop unconditionally.
- `stmt_While` stops ignoring `orelse`; no construct drops a clause silently any more (a `rg 'orelse' compiler/capture.py` review lists every statement handler and each either supports or refuses it).
- `items` loops keep refusing `else` with a clearer message: `` `else` on `items(n)` would run once per thread; put the code after the loop ``. Loops over generators and unrolled sequences accept `else` when the body has no `break`.
- Rows in `tests/frontend/test_control_flow.py`: a search loop (`for j in range(4): if x[j] == key: found = j; break` / `else: found = 99`), `while ... else` with and without `break`, a zero-iteration loop, nested loop-else.
**Check.** `T kt/frontend/test_control_flow.py -k else` passes on the CPU backend, expected values from Python references; the same kernels compile for cuda-python through `CONTROL`; CUDA rows as above. Failure case: `for i in items(n): ... else: ...` raises the new message.

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; two readers). Examples: 141_language_loop_bounds_exits_and_short_circuits.py:66-73 with 185, 190 (while-else runs when the test ends the loop, [100, 100]); 141:77-87 with 186, 190 (while-break skips the else, [2, 2]); 141:125-132 with 214-215 (zero-trip for-else gives 99); 141:91-99 with 196-198 (for-else with break, want built in Python); 140_language_match_break_and_guards_in_kernels.py:65-75 with 128-130 (for-else with break; no-hit lanes give 99; both devices) Not shown: Two qualifying examples exercise while-else, while-break, for-else with and without break, and the zero-trip else. Shown only in part: `for ... else` on `items(n)` refused with the item's message (the Check's failure case), else on generator and unrolled-sequence loops, and the `orelse` review of every statement handler.

##### [x] Short circuits {#control-shortcircuit}
Depends: #control-loop-else
Refs: 7, 8

**Do.** Preserve conditional evaluation and side effects for `and`, `or`, `not`, chained comparisons and the `any`/`all` folds, and lock it with an oracle that makes a wrongly evaluated operand visible. Verified working: a right operand that calls a helper with a store runs only when needed, in `if` and in `while` tests, and a constant left operand skips capturing the right operand. Verified broken: `any(x[j] > 1.0 for j in range(0, 100))` and `all(...)` evaluate every term (an out-of-range read at `j = 4` raised in the emulator even though `x[0]` already decided it), and `0.0 < x[i] < 2.0` is refused.
**Needs.** `compiler/capture.py` `visit_BoolOp` (L1409, builds a `short_circuit` flag and an `If` when the right operand expands into statements), `visit_Compare` (L1404, refuses chains), `fold` (L2177, the `any`/`all` branch synthesizes `If(elt, [result = True])`), `Builder.hold`, `compiler/exits.py` (#control-break), the emulator's `memcheck` (an out-of-range read raises `IndexError`, so a guarded read is observable).
**Deliver.**
- `visit_Compare`: a chain `a < b < c` becomes `a < b and b < c` with each middle operand held once (`Builder.hold`) and evaluated in order, as Python does; the refusal message is removed.
- `fold` for `any`/`all` with a single `for` clause that iterates a `range`, `reversed` or `zip` of ranges (the loops #control-break supports): the synthetic `If` also executes `break` once the answer is decided. With several clauses, a register-sequence clause or a generator-expansion clause the fold keeps evaluating every term, and the docstring of `fold` and the cases table say so (a documented deviation, tested, not hidden).
- Non-bool operands (`x or default`) stay refused: `` condition must be bool, got f32 ``; a row in the table pins it.
- `tests/kernels/control.py` rows: `guard_oob` (`i < n and x[i] > 0.0` with `n` smaller than the launch), `or_effect` and `and_effect` (a helper `bump(out, i)` that increments memory), `not_short`, `chained_compare`, `any_early` (reads beyond the array after the decisive element), `all_early`, `any_two_clauses` (documented).
**Check.** `T kt/frontend/test_control_flow.py -k short` passes on the CPU backend: `guard_oob` raises no `IndexError` in the emulator, `any_early` over a 4-element array with `range(0, 100)` returns the Python value and raises no `IndexError`, `chained_compare` gives the Python answers on `[-1, 0.5, 2, 3]`. Failure case: with the `break` removed from the fold, `any_early` fails in the emulator with `IndexError: read of x[4] is outside shape (4,)`.

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; two readers). Examples: 140:27-37 classify, `case 0 | 1`, `case 2`, `case _` on a runtime u32, asserted at 105 against np.select; 140:40-50 width, `match x.dtype` with `T.f16 | T.bf16`, `T.f32`, `_`, asserted at 116 (bits 16 / 32 / 64 per dtype); 140:53-61 lanes, `match target` with `targets.NV()`, asserted at 122; 146:30-37 runtime_arms, guard `case k if k > 2` and bare capture `case v`, asserted at 156 == [1, 5, 2] (a dropped guard gives 5 for x = 1); 146:41-53 capture_time_arms, `case True` and `case None` skipped for capture-time 1, asserted at 161 == [22, 22]; 146:57-64, 67-72, 75-80, 83-88 refused forms, each message asserted through refused() at 164-184 (`None` in a runtime match; register sequence `(1, 2)`; dict pattern with the full MATCH_FORMS text; string pattern). Not shown: ACCEPT. Do clause no example shows: "a match with no matching case does nothing" (every arm set in 140 and 146 ends in a wildcard). The host match at 460:145-160 is not counted.

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; two readers). Examples: 126:69, 71 (all over [0, 2, 3, 4] runs 1 term; over [2, 3, 0, 4] runs 3); 126:75, 77 (not on a helper runs the operand once); 126:82 (0 < m(x) < 2 runs the middle operand once, matches Python); 141:144 (any over a generator with a counting helper), 141:221-222 and 228-229 (counters asserted after the fold). Not shown: Early exit, chained comparison evaluate-once, and not are asserted on both devices. Unshown: several-clause any/all (documented deviation in Deliver) and the non-bool operand refusal.

##### [x] Pattern matching {#control-match}
Depends: #control-shortcircuit
Refs: 7, 8

**Do.** Admit the typed pattern forms that capture-time `match` supports and explicitly reject every other form with the form named. Verified accepted: literal values (`case 3 | 4`), dtype values (`case T.f16 | T.bf16`), `as` bindings, constant guards, `case _` and a bare capture name, `None`/`True`/`False`, target-family classes (`case targets.Nvidia()`), and a `match` with no matching case does nothing. Verified poor: a sequence subject such as `match (1, 2)` is called "the runtime value" though it is a capture-time register sequence; sequence, mapping, star and class-with-arguments patterns fail with `unsupported pattern` without saying what is supported; `case 'a'` fails with `unsupported literal`.
**Needs.** `compiler/capture.py` `stmt_Match` (L3221, subject must be `Const | TypeVal | Auto | TargetVal`), `match_pattern` (`MatchValue`, `MatchSingleton`, `MatchAs`, `MatchOr`, `MatchClass` with no arguments), `tests/kernels/vocabulary.py` (`matches`, `match_facts`), `examples/working/contracts/language/07_python_in_kernels.py` (`width`, `lanes`, the `REFUSED` table).
**Deliver.**
- The accepted forms as a documented constant `MATCH_FORMS` in `capture.py`, quoted by every refusal: `` unsupported pattern `{'a': v}` in a capture-time match; supported: literal, dtype, `None`/`True`/`False`, `|`, `as`, `_`, and target classes without arguments ``.
- A subject that is a register sequence or a string is reported as such (`` `(1, 2)` is a register sequence: unpack it with `a, b = ...` and match the parts ``), not as a runtime value.
- Rows in `tests/frontend/test_control_flow.py`: each accepted form selects the right arm on the CPU backend; each refused form raises the message with its pattern text.
**Check.** `T kt/frontend/test_control_flow.py kt/frontend/test_iteration.py -k match` pass. Failure case: `match 1:` with `case {'a': v}` raises a `CaptureError` containing `supported: literal, dtype`.

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; two readers). Examples: 140:27-37 classify, `case 0 | 1`, `case 2`, `case _` on a runtime u32, asserted at 105 against np.select; 140:40-50 width, `match x.dtype` with `T.f16 | T.bf16`, `T.f32`, `_`, asserted at 116 (bits 16 / 32 / 64 per dtype); 140:53-61 lanes, `match target` with `targets.NV()`, asserted at 122; 146:30-37 runtime_arms, guard `case k if k > 2` and bare capture `case v`, asserted at 156 == [1, 5, 2] (a dropped guard gives 5 for x = 1); 146:41-53 capture_time_arms, `case True` and `case None` skipped for capture-time 1, asserted at 161 == [22, 22]; 146:57-64, 67-72, 75-80, 83-88 refused forms, each message asserted through refused() at 164-184 (`None` in a runtime match; register sequence `(1, 2)`; dict pattern with the full MATCH_FORMS text; string pattern). Not shown: ACCEPT. Do clause no example shows: "a match with no matching case does nothing" (every arm set in 140 and 146 ends in a wildcard). The host match at 460:145-160 is not counted.

##### [x] Runtime match {#lang-match-runtime}
Depends: #control-match
Refs: 7, 8

**Do.** Let `match` on a runtime integer or `bool` with literal, `|` and wildcard arms run (Proposed): it lowers to an `if`/`elif` chain, evaluates the subject once, takes the first matching arm and falls through to nothing when none matches, exactly as Python. Other pattern forms keep their explained refusal.
**Needs.** `stmt_Match` (the runtime-subject branch raises `match needs a capture-time subject ... use if`), `Builder.hold`, `stmt_If`, `tests/kernels/control.py`.
**Deliver.**
- `stmt_Match`: when the subject is a runtime `Expr` of integer or bool type, hold it once, and build the chain: `case a | b` becomes `s == a or s == b` (through `visit_BoolOp`), `case _` the final `else`, a guard `if g` is `and g` (a guard may be a runtime condition here, evaluated only after the pattern matched, never before). A float or tensor subject, a capture name that binds the runtime value (`case v:` is allowed: it binds `v` to the held subject), a string or sequence pattern raise the refusal of #control-match.
- Rows: arms with `|`, wildcard, guard with a runtime condition, no match, subject with a side effect (a helper increments memory; it must run once), a duplicate arm (the first wins).
**Check.** `T kt/frontend/test_control_flow.py -k runtime_match` passes against plain-Python references on the CPU backend; kernels join `CONTROL` for the cuda-python compile tests. Failure case: `match x[i]:` on an f32 subject raises `` match on a runtime value needs an integer or bool subject, got f32 ``.

#### [x] Values and helpers {#api-values}
Refs: 7, 8

**Do.** Support tuple and struct returns, unpacking, bounded comprehensions and static closures, refuse array views and unbounded per-thread allocation with the fix named, and distinguish launch-planned result allocation (owned by #outputs) from per-thread allocation. Verified working: tuple and struct returns from inlined helpers, `first, *rest = [...]`, bounded list comprehensions, a helper returning its tensor argument, aliasing `y = x`. Done when its three children are done.
**Needs.** The children; `compiler/capture.py` `inline` (L1924), `compile_sequence`, `bind_argument`.
**Deliver.** Nothing of its own.
**Check.** The checks of the children.

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; two readers). Examples: 131:60 (refusal fragments asserted for a mid-body return in an entry kernel and in a helper); 131:87 (trailing return of a new array equals [1, 2, 4]); 142:107-108 (two returns in a helper refused, "`return` must be the last statement", no writes); 142:124-125 (value return refused at the expression, no writes); 142:82 (refusal points at the source line). Not shown: Refusals and the trailing return are asserted on both devices. The item's Deliver line refusing every entry-kernel return expression is too broad: 105 and 175 return arrays from entry kernels and pass, as the writer's TEXT says.

##### [~] Result syntax {#lang-return-capture}
Depends: #control-condition
Refs: 7, 8

**Do.** Own the capture-side syntax and refusals of `return` and nothing else: no `return` is ever dropped or merged silently. The returned-array contract (`return x + 2`, allocation, ownership) belongs to #return-contract and #return-python (M2); this task leaves them one place to plug in. Measured: a top-level `return y` in an entry kernel is accepted and the value dropped (`Builder.kernel` never reads `self.returned`); `return x + 2` fails with `expected a value, got a tensor: x`; bare `return` fails with the contradictory `a kernel or inlined function must return a value or nothing at its end`; `return None` fails with `unsupported literal None`; and an inlined helper `if c: return a` / `else: return b` captures and silently returns the last branch only (`clamp(x)` over `[0.5, 2, 3, 0.25]` gave `[0.5, 2, 3, 0.25]`, expected `[0.5, 1, 1, 0.25]`).
**Needs.** `compiler/capture.py` `Builder.kernel` (L527), `Builder.inline` (the `code after return is not supported` check only sees top-level statements that follow a `return` already recorded, so a `return` nested in `if`/`else` slips through), `stmt_Return` (L2953), `visit_Constant`, `tests/kernels/vocabulary.py`.
**Deliver.**
- `Builder.check_returns(fn)`, called by `kernel` and `inline` before the body is captured: it collects the `Return` nodes of `fn` (not of nested definitions) and accepts a function whose only `return` is its last top-level statement; any other `return` raises `CaptureError` at the statement: `` `return` must be the last statement; assign the result in each branch and return it once at the end ``.
- A final bare `return` or `return None` is accepted as a no-op in an entry kernel and in an inlined helper without a result. In an entry kernel `return <expression>` raises `CaptureError` at the expression: `` a kernel cannot return a value yet: write the result to an output parameter (returned arrays are planned: #return-contract) ``, replacing `expected a value, got a tensor`; generators keep `yield`. The refusal lives in one method `Builder.entry_result(fn, returned)` that #return-grammar later replaces.
- Rows in `tests/frontend/test_values.py` (new): the five cases above with their messages, and the helper `clamp` rewritten with a single trailing `return` giving `[0.5, 1, 1, 0.25]` on the CPU backend.
**Check.** `T kt/frontend/test_values.py kt/frontend kt/compiler/test_capture.py` pass. Failure cases: the two-branch `clamp` raises the `must be the last statement` error (before the fix it ran and returned wrong values); `return x + 2` raises the entry-kernel message; `return` at the end of an entry kernel captures.

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; two readers). Examples: 147:29-32 and 89-91, a lambda closes over a runtime local and the map gives [2, 4, 6, 8] (asserted at 91); 147:35-46 and 96-98, a local helper reads the enclosing binding at each call, asserted at 97-98 (first == x + x[0], second == x + x[1]); 147:49-59 and 102-107, `nonlocal` refused, message asserted through refused() (105); 147:62-68 and 108-113, recursion refused, asserted (111); 145:80-93 closures: rebinding scale between the loops changes the second loop, asserted at 132-133 (before == 2x, after == 3x + x[0]), which early binding would fail. Not shown: ACCEPT. Do refusals no example shows: `global`, a returned local helper, a helper stored in a tuple, a decorator on a local def, and default arguments reading runtime values. 180 is not relied on.

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; two readers). Examples: 147:29-32 and 89-91, a lambda closes over a runtime local and the map gives [2, 4, 6, 8] (asserted at 91); 147:35-46 and 96-98, a local helper reads the enclosing binding at each call, asserted at 97-98 (first == x + x[0], second == x + x[1]); 147:49-59 and 102-107, `nonlocal` refused, message asserted through refused() (105); 147:62-68 and 108-113, recursion refused, asserted (111); 145:80-93 closures: rebinding scale between the loops changes the second loop, asserted at 132-133 (before == 2x, after == 3x + x[0]), which early binding would fail. Not shown: ACCEPT. Do refusals no example shows: `global`, a returned local helper, a helper stored in a tuple, a decorator on a local def, and default arguments reading runtime values. 180 is not relied on.

##### [x] Local functions {#lang-closures}
Depends: #lang-return-capture
Refs: 7, 8

**Do.** Support static closures: a `def` or `lambda` inside a kernel body is a local helper, expanded where it is called, whose free variables are the enclosing scope's bindings at the call (Python's late binding, which inlining gives for free). Measured: both are refused with `unsupported construct FunctionDef` and `Lambda`.
**Needs.** `compiler/capture.py` `inline` (builds a fresh `scope` dict, so a local helper needs the enclosing env chained), `FunctionVal` and `bind_argument` (a `FunctionVal` argument is already accepted by helpers), `unsupported`, `Module.lookup`.
**Deliver.**
- `stmt_FunctionDef` binds `FunctionVal(module, fn, env=self.env)` under the name; `visit_Lambda` builds the same value from a synthetic one-`return` function; `inline` resolves free names through the captured env after the parameters. A local helper is passed as an argument and called like any `FunctionVal`.
- Refused with explained errors: `nonlocal` and `global` (`` `nonlocal` is not supported: return the new value and assign it ``), recursion, a local helper returned from a function or stored in a tuple, a decorator on a local `def`, default arguments that read runtime values.
- Rows in `tests/frontend/test_values.py`: a closure over a capture-time `Const` and a runtime local, a lambda passed to a helper, a closure called twice with different enclosing values, and each refusal.
**Check.** `T kt/frontend/test_values.py -k closure` passes on the CPU backend against plain-Python references. Failure case: a local `def` that assigns an enclosing variable under `nonlocal` raises the message above.

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; two readers). Examples: 147:29-32 and 89-91, a lambda closes over a runtime local and the map gives [2, 4, 6, 8] (asserted at 91); 147:35-46 and 96-98, a local helper reads the enclosing binding at each call, asserted at 97-98 (first == x + x[0], second == x + x[1]); 147:49-59 and 102-107, `nonlocal` refused, message asserted through refused() (105); 147:62-68 and 108-113, recursion refused, asserted (111); 145:80-93 closures: rebinding scale between the loops changes the second loop, asserted at 132-133 (before == 2x, after == 3x + x[0]), which early binding would fail. Not shown: ACCEPT. Do refusals no example shows: `global`, a returned local helper, a helper stored in a tuple, a decorator on a local def, and default arguments reading runtime values. 180 is not relied on.

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; two readers). Examples: 151:65 (refused helper asserts the fragment); 151:84 ("a slice needs an upper bound"); 151:89-90 ("x.reshape(-1)" and "reshape"); 157:60 (refused helper asserts the view-argument fragment), 157:75, 85 (refused calls), 157:81-83 (the fixed path writes nothing on refusal and returns correct row sums). Not shown: Slice, reshape, runtime-length list and view-argument refusals are asserted on both devices. The x.T line is shown by 151's docstring and refused-list (fragment line not re-read here). Unshown: first(x[i:i+4]) with "is not a tensor".

##### [~] Views and allocation refusals {#lang-values-refusals}
Depends: #lang-closures
Refs: 7, 8

**Do.** Make the unsupported value forms fail with the supported spelling named. Measured: a row view passed to a helper (`rowsum(x[i])` with `x: Matrix`) fails with `tensor x has 2 axes but 1 indices were given`, `x[i, :]` with `a slice needs an upper bound`, `first(x[i:i+4])` with `` `r` is not a tensor ``, `x.T` and `x.reshape(-1)` with `no attribute` / `unsupported call`. Sub-views as first-class values need the view descriptor of #layout-descriptor and are refused until then. Unbounded per-thread allocation is already refused (`a list needs a length known at capture, got the runtime length from range(n): use a Vector, a generator ... or ...`); launch-planned result allocation is #outputs.
**Needs.** `compiler/capture.py` `inline` (L1924; it evaluates the call arguments with `self.binding(given[p.arg])`, where the partial-index and slice errors surface), `visit_Subscript` (L925), `compile_sequence` (the allocation refusal and its wording), `tests/frontend/test_iteration.py` (the existing refusal table for lists, sets, dicts).
**Deliver.**
- In `inline`, an argument node that is a `Subscript`, a slice or an `Attribute`/`Call` method view, bound to a parameter whose annotation resolves to a `TensorType`, re-raises the `CaptureError` of `binding` as a view refusal at the argument: `` a view of `x` cannot be passed as a tensor yet (views: #layout-descriptor); pass `x` and the row index `i` to the helper instead ``.
- The allocation refusal keeps its text and gains the pointer to launch-planned results: `` ... for a result allocated per launch see #return-contract ``.
- Rows in `tests/frontend/test_values.py`: the five view forms above with their messages, the runtime-length list, and a bounded list comprehension that stays accepted.
**Check.** `T kt/frontend/test_values.py kt/frontend/test_iteration.py` pass. Failure case: `rowsum(x[i])` raises a message containing `pass x and the row index`.

#### [~] Constants and mutation {#api-constants}
Refs: 7, 8

**Do.** Keep constexpr distinct from runtime `int`, spell `-inf`, refuse in-place operations on temporaries, and make generic struct configuration bind its type parameters. Done when its two children are done. Verified already right: a runtime `int` where a constant is required fails with `must be a capture-time constant ... got the runtime value n` (loop step, slice extent, tile size, match subject, guard); `(x[i] + 1.0).sqrt_()` fails with `` `sqrt_` updates a tile variable in place, but `x[i] + 1.0` is not one; use `sqrt` ``; assigning to a `Const` field fails with `cannot assign to c.rows`.
**Needs.** The children; `frontend/records.py` (`Const`, `struct`), `compiler/source.py` `FieldDef.is_const`.
**Deliver.** Nothing of its own.
**Check.** The checks of the children.

Triage, 2026-11-12: partly built. Missing: lang-const-struct proof (Const[F] field captured and run with f16 and f32 on apple_m4).

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; two readers). Examples: 181:26-29 nan_lanes stores math.nan and `out != out` is true inside the kernel (60-61); 181:33-35 shift_by_inf, x + math.inf is inf for every finite x (66), which a finite stand-in fails; 181:39-44 running minimum from math.inf against numpy.minimum.accumulate (72); 181:48-50 and 75-81 float("inf") refused, the message asserted to name krn.math.inf and krn.math.nan (78); 204:43-48 sign_of_infinity, math.inf and -math.inf per sign, asserted at 73; 204:51-58 running maximum from -math.inf, asserted at 78; 140:88-94 running maximum from -inf, asserted at 142 (values alone would not separate -inf from a large finite value; 181 and 204 do); 520:34-48 softmax with -inf as the running maximum, asserted at 60. Not shown: ACCEPT. Do clauses no example shows: a Const[float] field default of -math.inf, the -1e999 literal (not probed), and the NVVM and Mojo lowerings (silo). 181 covers both devices; 204, 140 and 520 run on apple_m4 only.

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; two readers). Examples: 181:26-29 nan_lanes stores math.nan and `out != out` is true inside the kernel (60-61); 181:33-35 shift_by_inf, x + math.inf is inf for every finite x (66), which a finite stand-in fails; 181:39-44 running minimum from math.inf against numpy.minimum.accumulate (72); 181:48-50 and 75-81 float("inf") refused, the message asserted to name krn.math.inf and krn.math.nan (78); 204:43-48 sign_of_infinity, math.inf and -math.inf per sign, asserted at 73; 204:51-58 running maximum from -math.inf, asserted at 78; 140:88-94 running maximum from -inf, asserted at 142 (values alone would not separate -inf from a large finite value; 181 and 204 do); 520:34-48 softmax with -inf as the running maximum, asserted at 60. Not shown: ACCEPT. Do clauses no example shows: a Const[float] field default of -math.inf, the -1e999 literal (not probed), and the NVVM and Mojo lowerings (silo). 181 covers both devices; 204, 140 and 520 run on apple_m4 only.

##### [x] Infinity and NaN constants {#lang-const-inf}
Depends: #num-divzero-wrapping #tooling-hosts #lang-values-refusals
Refs: 7, 8

**Do.** Let a kernel spell `-inf`, `inf` and `nan` as capture-time constants and lower them on every backend. Measured: `float("-inf")` is `unsupported call float(...)`; `-math.inf` fails with `` undefined name `math.inf` ... write `from krn import math` `` even after `from krn import math` (`krn.math` has `pi`, `e`, `tau` and no `inf`); `-1e999` captures and then raises `NotImplementedError: infinite and NaN literals are not lowered in this slice` at lowering; the softmax and attention examples use `-3.0e38` and `-1.0e30` instead.
**Needs.** `math/__init__.py` (`pi: float`, `e`, `tau` and `__all__`; #num-divzero-wrapping edits this file), `compiler/capture.py` `package_value` (admits only `math.isfinite` floats), `visit_UnaryOp` (folds `-` on `Const`), the NVVM printer's float-constant lowering, `emulator/emulate.py` `val_Const`, `tests/helpers/units.py`.
**Deliver.**
- `krn.math.inf` and `krn.math.nan` (Proposed: `inf: float = _math.inf`, `nan: float = _math.nan`), exported; `package_value` returns `Const(PY_FLOAT, inf)` for them (the finite-only guard stays for every other name). The `undefined name math.inf` hint now holds (it says to write `from krn import math`, which now works), and `float(...)` in a kernel keeps its refusal with the added hint `` use `krn.math.inf` and `krn.math.nan` for non-finite constants, `T.f32(x)` to convert ``.
- Each lowering writes a non-finite float as one typed constant: the NVVM printer an LLVM IR float constant in hexadecimal form, the llvmlite CPU backend the same IR constant, the Apple GPU backend (Mojo) Mojo's `inf` and `nan`; the emulator writes `float("inf")` and `float("nan")`. The range rule for finite float literals belongs to #api-promotion-cases; here `inf` and `nan` are simply always representable in a float type.
- `tests/kernels/constants.py` (new) with the kernels below, registered as `("constants", name, None)` in `tests/helpers/units.py` so the cuda-python tests compile them.
- `tests/frontend/test_constants.py` (new): `m = f32(-math.inf); for j ...: m = max(m, x[j])` over `[3, 1, 2]` gives 3, over an all-`-inf` row gives `-inf`; `nan != nan`; `x + math.inf` is `inf`; a `Const[float]` field default of `-math.inf` works. Oracle: numpy.
**Check.** `T kt/frontend/test_constants.py` passes on the CPU backend; `T kt/backends/test_cuda_python.py -k constants` compiles the unit through the NVVM printer; the CUDA row runs on silo (`-k "constants and cuda"`). Failure case: `float("inf")` in a kernel raises a `CaptureError` containing `` use `krn.math.inf` `` (the `unsupported call float(...)` message gains that hint).

Triage, 2026-11-12: built, its proof to redo. krn.math.inf and krn.math.nan exist (probe prints inf and nan). capture.py:1819 carries the 'use krn.math.inf and krn.math.nan' hint. Example 204 exits 0 on apple_m4 (run here, once). Not shown: silo or CUDA lowering, the CPU rows (no CPU backend), and the float('inf') refusal test. Next proof: example 204 run on apple_m4 and silo as the device proof.

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; two readers). Examples: 181:26-29 nan_lanes stores math.nan and `out != out` is true inside the kernel (60-61); 181:33-35 shift_by_inf, x + math.inf is inf for every finite x (66), which a finite stand-in fails; 181:39-44 running minimum from math.inf against numpy.minimum.accumulate (72); 181:48-50 and 75-81 float("inf") refused, the message asserted to name krn.math.inf and krn.math.nan (78); 204:43-48 sign_of_infinity, math.inf and -math.inf per sign, asserted at 73; 204:51-58 running maximum from -math.inf, asserted at 78; 140:88-94 running maximum from -inf, asserted at 142 (values alone would not separate -inf from a large finite value; 181 and 204 do); 520:34-48 softmax with -inf as the running maximum, asserted at 60. Not shown: ACCEPT. Do clauses no example shows: a Const[float] field default of -math.inf, the -1e999 literal (not probed), and the NVVM and Mojo lowerings (silo). 181 covers both devices; 204, 140 and 520 run on apple_m4 only.

##### [~] Struct configuration {#lang-const-struct}
Depends: #lang-const-inf
Refs: 7, 8

**Do.** Let a generic struct whose type parameter is fixed by a `Const` field capture, and lock the constexpr-versus-runtime rules in one table. Measured: `@struct class Cfg[F: FloatingPoint]: dtype: Const[F] = T.f32` with `consts={"c": {"rows": 8, "dtype": T.f16}}` fails with `struct parameter F is unbound; pass dtypes={'c.F': ...}`, though the constants supply it.
**Needs.** `compiler/capture.py` `bind_types`, `struct_types` (binds a type parameter only from `Vector|Matrix|Tensor3` fields), `const_field` (turns a type value into `TypeVal`), `compiler/source.py` `StructDef`, `FieldDef.is_const`, `runtime/runtime.py` `_consts`, `_dtypes`, `tests/frontend/test_generics.py` (struct binding tests).
**Deliver.**
- `struct_types` also binds a type parameter from a `Const[F]` field whose supplied or default value is a number type; a conflict with a tensor field raises the existing `struct parameter F disagrees` error with both field names.
- `tests/frontend/test_constants.py`: the configuration above captures and runs with f16 and with f32; the constexpr table: each of loop step, slice extent, tile size, match subject, match guard and `Const` read rejects a runtime `int` with `known at capture` and accepts a literal, a target fact and a `Const` field.
**Check.** `T kt/frontend/test_constants.py kt/frontend/test_generics.py` pass. Failure case: two `Const[F]` fields of one parameter with different types raise the disagreement error.

#### [~] Number protocols {#api-numbers}
Depends: #module-floating #lang-const-struct
Refs: 7, 8

**Do.** Keep the device numeric types registered with the `numbers` ABCs without inheriting from `int` or `float`, and make the host side of a boxed scalar explicit. Verified: `isinstance(T.u8(3), numbers.Integral)`, `isinstance(T.f32(1.0), numbers.Real)` hold, `isinstance(T.u8(3), int)` is false, `math.sqrt(T.f16(9.0)) == 3.0` and `[10, 20, 30][T.u8(1)]` work; but `T.u8(3) + 4` raises `NotImplementedError: API sketch: signatures only`, `T.u8(3) == 3` is `False`, and `isinstance(x, T.f32)` raises `TypeError: Subscripted generics cannot be used with class and instance checks`.
**Needs.** `types/numbers/scalar.py` (`Scalar`), `integer.py`, `floating.py` (the `numbers.Integral.register(uint)` lines and their docstring from `frontend/numerics.py`), `tests/frontend/test_numbers.py` `test_host_number_protocol_and_tensor3`, `compiler/capture.py` (`unsupported call float(...)`), the `todo()` helper changed by #api-stub-honesty.
**Deliver.**
- Host boxes (Proposed): `Scalar.__eq__` and `__hash__` compare `(dtype, value)` for two boxes and by value with a Python number, with `hash(box) == hash(box.value)` so the ABC contract holds; arithmetic operators raise `TypeError("T.u8 values compute inside a kernel; use int(x) or float(x) for host arithmetic")`, replacing `NotImplementedError`. `T.is_instance(value, dtype)` (Proposed) answers the `isinstance` question that subscripted aliases cannot, using `type(value).__orig_class__`.
- In a kernel, `int(x)`/`float(x)` stay refused, and the message names the replacement: `` use `T.f32(x)` or `x.to(T.f32)` ``.
- `tests/frontend/test_number_protocols.py` (new): the ABC registration table (`uint`/`sint` Integral, `fp` Real, `cfp` Complex, `Packed` none, `bool` not registered), `not issubclass(uint, int)`, `u8(3) + u32(4)` rejected statically (a `# error` line in a new `tests/typing/numbers_bad.py`, picked up by the harness of #module-tensor) and at capture with `dtype mismatch in +: u8 and u32; convert one side`, explicit `u64(x)` widening and `u3(x)` keeping low bits on the CPU backend, and the rows added by #module-floating.
**Check.** `T kt/frontend/test_number_protocols.py kt/frontend/test_numbers.py` pass. Failure cases: `T.u8(3) + 4` raises the host-arithmetic `TypeError`; a kernel calling `float(x[i])` raises the message naming `T.f32(x)`.

#### [ ] Escape hatch {#api-escape}
Depends: #api-exports
Refs: 7, 8

**Do.** Design intrinsic registration and per-target lowering with typed operands, effects and honest capability checks, and keep the withheld names (`intrinsic`, `Intrinsic.lower`, `ptx`, `amdgcn` and the Apple GPU escape) in this task until it builds them; device async roles wait for the separate execution model (M5). This is a design task with executable acceptance: the target behavior is written as strict-xfail tests that flip when built.
**Needs.** `frontend/kernel.py` (`Intrinsic`, `intrinsic`, `ptx`, `amdgcn` and the Apple GPU escape: sketches), `facts/intrinsics/` and `facts/catalog.py` (the built-in intrinsic tables with a lowering per target), `compiler/capture.py` (`INTRINSICS`, `call_*` handlers, `available`), `dispatch/registry.py`.
**Deliver.**
- The design, written as the docstring of `Intrinsic` and checked by `tests/compiler/test_escape.py` (new): `@intrinsic` registers a typed contract (parameter and result dtypes, effect: pure | memory | barrier), `Intrinsic.lower(Target family, when=predicate)` registers one lowering text template per target family, and capture refuses with the existing `TargetError` wording (`feature, target, reason, instead`) when no lowering matches the target; a lowering may not change the declared types.
- Strict-xfail rows (the test imports the sketches from `krn._internals.escape`, where #api-exports parked them): a user intrinsic `add_one` with a CPU lowering, an NVVM lowering and a Mojo lowering (the Apple GPU backend is deferred) runs on the CPU backend and compiles for cuda-python; calling it on a target without a lowering raises the `TargetError`; `ptx(t"...", f32)` on a non-NVIDIA target raises the `TargetError`.
**Check.** `T kt/compiler/test_escape.py` shows the rows as `xfailed` (strict: the run fails the day one passes without removing the mark). Failure case: removing a mark while the behavior is absent fails the suite.

Triage, 2026-11-12: reopened, not built. The escape design is absent: no typed @intrinsic registration, no Intrinsic.lower per target and no strict-xfail tests (tests/compiler/test_escape.py does not exist); intrinsic is still exported (import probe), contrary to the withhold decision; krn.lang.nv (130 public names) is the vendor raw surf….

#### [~] Framework contract audit {#api-framework-audit .research}
Refs: 7, 8

**Do.** Use PyTorch and JAX documentation to discover edge cases and choose krn's semantics explicitly; the output is a case table with the framework behavior, the krn choice and its test. Done when its five children are done.
**Needs.** The sources of the brief (JAX dtype promotion, JAX Common Gotchas, PyTorch tensor attributes, PyTorch broadcasting notes); neither framework is imported by the tests.
**Deliver.** `tests/frontend/test_framework_cases.py` (new, created by #api-promotion-cases): a module-level `CASES` table `(topic, framework behavior as recorded text with the URL, krn choice, test name)` that the children extend, plus a test asserting every row names an existing test function.
**Check.** `T kt/frontend/test_framework_cases.py` passes; each child adds its rows.

##### [x] Literal conversion {#api-literal-decision .decision}
Refs: 7, 8, 173, 175, 9, 449

Accepted: preserve the tensor type for compatible Python literals and check their range; reject out-of-range literals with OverflowError and require an explicit cast for widening, leaving mixed typed operands to their separate promotion contract.

```python

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; two readers). Examples: 121:62 (refused helper asserts fragment), 121:86 ("70000.0 does not fit f16"), 121:94 ("200 does not fit i8"), 121:103, 106 (f16 + 1 keeps f16; f16 + 2049 gives 2048); 127:93 (refused helper asserts fragment), 127:122 ("literal 200 does not fit i8"), 127:128 ("literal -1 does not fit u8"), 127:134 ("literal 70000.0 does not fit f16"), 127:110-111 (f16 + 1 keeps f16). Not shown: Literal range and mixed dtype refusals are asserted on both devices. The "both CaptureError and OverflowError" clause is shown by 272:58-59 (isinstance and fragment asserted, not in this item's cited set). Unshown: the zero-dimensional mixed pair, which 127 lists in its refused calls (not re-read here).
# Accepted contract; implementation remains planned.
f16_tensor + 1    # f16 result
i8_tensor + 200   # OverflowError at literal conversion
i8_tensor + 1     # OverflowError if an element is 127
```

##### [~] Scalar promotion {#api-promotion-cases .contract}
Depends: #api-literal-decision #num-divzero-capture
Refs: 7, 8, 173, 175, 9, 449

**Do.** Implement the accepted tensor-preserving Python-literal conversion and range checks, then specify mixed typed operands separately, including zero-dimensional tensors, signed/unsigned pairs and integer/float mixtures. Measured: `f16_tensor + 1` keeps f16; `x_i8 + 200` and `x_u8 + (-1)` are refused at capture with `literal 200 does not fit i8` (a `CaptureError`, not the accepted `OverflowError`; #num-divzero-capture turns it into `ConstantOverflowError`, both a `CaptureError` and an `OverflowError`); `f16_tensor + 70000.0` is accepted; every mixed typed pair (`f32 + f16` scalar, `i8 + u8`, `i32 + f32`, `i32 + 1.5`) is already refused with `dtype mismatch in +: A and B; convert one side`.
**Needs.** `compiler/capture.py` `coerce` (the literal range check) and `exact`, `compiler/dtypes.py` `Dtype.fits`, `Arithmetic` (`arith.common`), `tests/frontend/test_numbers.py`.
- For compatible literals, `f16_tensor + 1` retains f16 and `i8_tensor + 200` raises `OverflowError` without automatic widening; an explicit wider tensor conversion must precede the operation.
- Check literal conversion independently of arithmetic overflow, so a fitting literal `1` does not make `i8(127) + 1` safe.
- Range checks do not require exact floating-point representation; ordinary rounding remains governed by the numerical contract.
- A zero-dimensional tensor is a typed operand, not a weak Python literal; record the mixed-type result or explicit refusal before claiming a complete promotion rule.
**Deliver.**
- `Dtype.fits` for floats: a finite literal whose magnitude exceeds the largest finite value of the dtype is out of range (`70000.0` for f16 raises `ConstantOverflowError`); a literal that merely rounds (`2049` into f16) is accepted. `inf`/`nan` constants come from #lang-const-inf and are always in range for floats.
- The mixed-operand rule recorded as a table in `tests/frontend/test_framework_cases.py`: every pair of distinct typed operands, including a zero-dimensional tensor parameter (`s: T.f16` next to an f32 tensor), is refused with the `dtype mismatch` message and the explicit conversion shown; the only implicit widening stays confined to the accumulation contexts (`sum(..., acc=)`, mixed tile products). Rows with PyTorch (`torch.result_type` promotes 0-dim tensors only within a category) and JAX (weak types) behavior recorded as text with the URLs of the brief.
- `tests/frontend/test_numbers.py` rows for the three accepted lines of #api-literal-decision on the CPU backend.
**Check.** `T kt/frontend/test_framework_cases.py kt/frontend/test_numbers.py -k "literal or promotion"` pass: `x_i8 + 200` raises an exception that is both `CaptureError` and `OverflowError`, `x_f16 + 1` has dtype f16, a launch with an element 127 and `x_i8 + 1` raises `OverflowError` at run time (needs #num-divzero-lowering; until it lands this row is a strict xfail). Failure case: `s_f16 + x_f32` raises the `dtype mismatch` message with `convert one side`.

##### [x] Broadcast boundaries {#api-broadcast-cases .contract}
Depends: #api-promotion-cases
Refs: 7, 8, 176, 9

**Do.** Define scalar, zero-length and singleton broadcasting and reject in-place or `out` writes that require a different destination shape, with a table that pins today's behavior. Measured: a `(4, 1)` row against a `(1, 4)` row broadcasts to `(4, 4)` (the causal-mask idiom with `arange(..., rank=2)`); a `(4, 4)` tile plus a `(4,)` tile broadcasts along the trailing axis; `a += b` where `b` is larger than `a` fails with ``tile `a` is f32 (4, 1), cannot become f32 (4, 4)``; storing a `(4, 1)` tile into a `(4, 4)` slice fails with `cannot store f32 tile (4, 1) into f32 slice (4, 4)`; a zero-extent slice fails with `slice extent must be positive, got 0`.
**Needs.** `compiler/capture.py` (`binary` on tile operands, `stmt_AugAssign`, the store shape check), `tests/frontend/test_tile_ops.py`, `tests/compiler/test_validity.py`.
**Deliver.**
- `CASES` rows in `tests/frontend/test_framework_cases.py` and kernels in `tests/kernels/values.py` (new; also used by #api-capture-effects) for: scalar with tile, singleton with full, trailing-axis rank lift, in-place growth refused, store-shape mismatch refused, zero-extent refused (the runtime meaning of a zero-length tensor is owned by #outputs; the capture-time refusal is the contract here), `out=` of the wrong shape refused with both shapes.
- PyTorch's broadcasting rules recorded as text with the URL; the two deliberate differences stated (zero-extent slices are refused at capture, an in-place operation never changes its destination shape, as in PyTorch).
**Check.** `T kt/frontend/test_framework_cases.py -k broadcast` passes (each accepted row against numpy broadcasting on the CPU backend). Failure case: the `(4, 1) += (4, 4)` row raises the `cannot become` message.

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; all 105 examples exit 0 on apple_m4 and neon). Examples: 510_tiles_convolve_with_pad_and_conv.py:70-74 (storing a 6 by 6 tile into an 8 by 8 slice refused before launch, asserted by the message `cannot store f32 tile (6, 6) into f32 slice (8, 8)`); 110_language_write_gelu_with_a_bias_in_tile_style.py:36 and 51 (a 1-D bias tile broadcasts along rows, asserted with allclose against NumPy).

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; two readers). Examples: 132:31-34 and 77-83, read of module variable SCALE refused, fragment asserted at 61; 132:37-41 and 84-90, mutation of COUNT refused (61); 132:44-47 and 91-97, standard library call refused (61); 132:50-53 and 98-100, scale passed as an argument, output equals x * scale (100); 146:121-124 and 205-209, read of list-valued module variable GLOBAL_SCALE refused, fragment asserted through refused() (206-209). Not shown: ACCEPT. Do clauses no example shows: `Const` fields stay frozen (`c.rows = 5` raising), and the effect table in the module docstrings (documentation, not an example).

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; two readers). Examples: 132:31-34 and 77-83, read of module variable SCALE refused, fragment asserted at 61; 132:37-41 and 84-90, mutation of COUNT refused (61); 132:44-47 and 91-97, standard library call refused (61); 132:50-53 and 98-100, scale passed as an argument, output equals x * scale (100); 146:121-124 and 205-209, read of list-valued module variable GLOBAL_SCALE refused, fragment asserted through refused() (206-209). Not shown: ACCEPT. Do clauses no example shows: `Const` fields stay frozen (`c.rows = 5` raising), and the effect table in the module docstrings (documentation, not an example).

##### [x] Capture effects {#api-capture-effects .contract}
Depends: #lang-const-inf
Refs: 7, 8, 174

**Do.** Specify whether each effect runs during capture or during device execution, and reject host mutation and mutable captured constants instead of allowing cache-dependent behavior. Measured: any module-level variable read in a kernel (`SCALE = 3.0`, `TABLE = [1.0, 2.0]`) fails with the unhelpful `undefined name SCALE`; mutation of one (`COUNT[0] += 1`) the same; `import random` gives `the standard library is not available in a kernel`.
**Needs.** `compiler/source.py` `Module.defs`, `Module.names` (kernel files are never imported: only `ast`), `compiler/capture.py` `package_value`, `stdlib_hint`, `roles` (`Role.FOLDED`: a call with capture-time constants is evaluated while capturing), `static_assert`, `static_warn`, `block.sync`, `print`, `assert`, `breakpoint`.
**Deliver.**
- The effect table in the module docstring of `compiler/capture.py` and in `tests/frontend/test_framework_cases.py`: at capture: `static_assert`, `static_warn`, `match` on facts, constant folding of foldable `int`/`bool` helpers, `len` of register sequences; on the device: `print`, `assert`, `breakpoint`, `block.sync`, atomics, stores; never available: host I/O, randomness, time, module state.
- `Module.variables`: the names assigned at module level; `package_value` raises `` module variable `SCALE` is not visible in a kernel (kernels read their arguments, `Const` fields, other kernels and `krn` names); pass it as an argument or a `Const` field `` for them, which keeps every kernel's cache key a function of its source, `consts` and `dtypes` only.
- `Const` fields stay frozen: `c.rows = 5` keeps raising `cannot assign to c.rows`.
**Check.** `T kt/frontend/test_framework_cases.py -k effects` passes. Failure case: a kernel reading `SCALE` raises the module-variable message with the name; a kernel using `random.random()` raises the stdlib message.

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; two readers). Examples: 132:31-34 and 77-83, read of module variable SCALE refused, fragment asserted at 61; 132:37-41 and 84-90, mutation of COUNT refused (61); 132:44-47 and 91-97, standard library call refused (61); 132:50-53 and 98-100, scale passed as an argument, output equals x * scale (100); 146:121-124 and 205-209, read of list-valued module variable GLOBAL_SCALE refused, fragment asserted through refused() (206-209). Not shown: ACCEPT. Do clauses no example shows: `Const` fields stay frozen (`c.rows = 5` raising), and the effect table in the module docstrings (documentation, not an example).

##### [~] Index failures {#api-index-failures .contract}
Depends: #api-capture-effects
Refs: 7, 8, 174

**Do.** Define masked and unmasked bounds behavior explicitly and keep Python-style errors, rather than copying JAX's clamped reads and dropped out-of-range writes. Measured: the emulator raises `IndexError: read of x[10] is outside shape (4,)` for `x[i + 10]`, for a write `out[i + 10]` and for `x[-1]`; the device lowerings read and write out of bounds silently until the checked lowering lands; a constant `x[-1]` captures without a word.
Built for the CPU, 2026-11-13 (lane cpu; owner: option B, the checked lowering on the host dialect first, no opt-in flag): on the CPU every scalar element access is checked: an index past the extent, or below zero (no wrap), raises `IndexError` naming the tensor, the axis, the index and the extent through the per-lane error channel (`Builder.checked_indices` in `compiler/capture.py`, called from the scalar load, the scalar store and the atomics; shared arrays use their static extent; a constant index of a shared array and the item of a `for i in items(n)` loop over the same extent take no check). The device lowerings stay silent until their checked lowering lands. Evidence: `tests/integration/test_cpu_index_checks.py` (7 cases) and the registry's unguarded repro, which now raises at the offending lane instead of corrupting the host heap (exit 245, the cause of the earlier neon crashes). Measured cost on neon (mid size, median of 3 to 5 launches, against the same run with the checks removed for measurement only): 1.04 to 1.30 times on the KernelBench classes measured (relu 1.30, mean reduction 1.23, depthwise convolution 1.13, matmul tile path 1.06, UTF-8 rows 1.29, hash and scan about 1.05), no class above 2 times; the next fold, proving `y[r, c]` in range when `y` is created from `x`'s shape, is not built; compile time not measured. Next proof: the same lowering on the device printers, and the strict-xfail rows below.

**Needs.** `compiler/capture.py` `visit_Subscript`, the `Dim` bounds in `compiler/ir.py`, `emulator/emulate.py` (the memcheck), `compiler/validity.py` (invalid lanes of tile slices), the error transport of #error-transport-design and #error-assert (device-side checked errors).
**Deliver.**
- The contract (Proposed) in the `Tensor` docstring and `tests/frontend/test_framework_cases.py`: a tile slice past the edge is masked (reads zero, not stored: the "invalid lane" rule, tested); a scalar index is unmasked: past the extent it raises `IndexError` naming tensor, axis, index and extent; a negative scalar index does not wrap, it is out of range (`IndexError`), because unsigned loop counters would make wrapping ambiguous.
- Capture: a constant index outside a known literal extent, and any constant negative index, raise `CaptureError` (`` index -1 is negative; krn indices do not wrap ``).
- `tests/frontend/test_index_failures.py` (new): the emulator rows for read, write and negative index pass as today; the same rows on the CUDA lane are `xfail(strict=True)` with reason `waits for #error-transport-design`, so the device gap is visible and flips to pass when the checked lowering lands.
**Check.** `T kt/frontend/test_index_failures.py` shows the emulator rows passing and the device rows as strict xfails; failure case: `out[0] = x[-1]` with a constant index raises the `krn indices do not wrap` `CaptureError`.

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; two readers). Examples: 146_language_match_forms_and_refused_vocabulary.py:30-37 with 155-157 (runtime match with guard and bare-name arm, [1, 5, 2]); 146:192-214 (break in a generator loop, returned array, module variable, view argument, each refused with its fragment asserted by `refused` at 143); 141:91-99 with 196-198 and 141:102-110 with 201-204 (for-else, break, continue); 141:218-223 (any stops after 2 of 4 terms, counter asserted); 140_language_match_break_and_guards_in_kernels.py:133-137 (short-circuit guard: a positive sentinel past the view makes an eager `and` fail at 137); 140:88-94 with 141-142 (running max from -inf); 145_language_factor_kernels_into_helper_functions.py:80-93 with 132-133 (local def and closure, asserted after the rebind) Not shown: Four examples, two of them on both devices, exercise every construct. Unshown: the Deliver names `07_python_in_kernels.py` under `examples/working/contracts/language/`, which does not exist, so "in the existing example" is not met literally; the out-of-range guard (`guard_oob`) is not written (140 uses a sentinel); the header line and the 08 closure example are not checked.

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; two readers). Examples: 146_language_match_forms_and_refused_vocabulary.py:30-37 with 155-157 (runtime match with guard and bare-name arm, [1, 5, 2]); 146:192-214 (break in a generator loop, returned array, module variable, view argument, each refused with its fragment asserted by `refused` at 143); 141:91-99 with 196-198 and 141:102-110 with 201-204 (for-else, break, continue); 141:218-223 (any stops after 2 of 4 terms, counter asserted); 140_language_match_break_and_guards_in_kernels.py:133-137 (short-circuit guard: a positive sentinel past the view makes an eager `and` fail at 137); 140:88-94 with 141-142 (running max from -inf); 145_language_factor_kernels_into_helper_functions.py:80-93 with 132-133 (local def and closure, asserted after the rebind) Not shown: Four examples, two of them on both devices, exercise every construct. Unshown: the Deliver names `07_python_in_kernels.py` under `examples/working/contracts/language/`, which does not exist, so "in the existing example" is not met literally; the out-of-range guard (`guard_oob`) is not written (140 uses a sentinel); the header line and the 08 closure example are not checked.

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; two readers). Examples: 146_language_match_forms_and_refused_vocabulary.py:30-37 with 155-157 (runtime match with guard and bare-name arm, [1, 5, 2]); 146:192-214 (break in a generator loop, returned array, module variable, view argument, each refused with its fragment asserted by `refused` at 143); 141:91-99 with 196-198 and 141:102-110 with 201-204 (for-else, break, continue); 141:218-223 (any stops after 2 of 4 terms, counter asserted); 140_language_match_break_and_guards_in_kernels.py:133-137 (short-circuit guard: a positive sentinel past the view makes an eager `and` fail at 137); 140:88-94 with 141-142 (running max from -inf); 145_language_factor_kernels_into_helper_functions.py:80-93 with 132-133 (local def and closure, asserted after the rebind) Not shown: Four examples, two of them on both devices, exercise every construct. Unshown: the Deliver names `07_python_in_kernels.py` under `examples/working/contracts/language/`, which does not exist, so "in the existing example" is not met literally; the out-of-range guard (`guard_oob`) is not written (140 uses a sentinel); the header line and the 08 closure example are not checked.

#### [~] Vocabulary example {#lang-vocabulary-example}
Depends: #lang-match-runtime #lang-closures #lang-values-refusals #lang-const-struct #lang-debug-module
Refs: 7, 8

**Do.** Show every construct of this feature in the existing example, with assertions that fail, so the documentation and the oracle agree.
**Needs.** `examples/working/contracts/language/07_python_in_kernels.py` (after #device-example-port has made it device-neutral: it selects the CPU with `krn.device(0)` by design, per that task), `08_helper_functions.py`, `tests/examples/test_examples.py`.
**Deliver.** In `07_python_in_kernels.py`: a kernel with `for ... else`, `break` and `continue` (a first-hit search), a short-circuit guard that would read out of range, a runtime `match`, a `-math.inf` running maximum, and a local helper; each result is compared with numpy through an `assert`; the `REFUSED` table gains `break` in a generator loop, `return` of an array, a module variable, and a view argument, each asserting the message fragment. The header lists the new topics. `08_helper_functions.py` gains a closure example. The example uses only public imports (`krn.math`, `krn.debug`).
**Check.** `mb proc timeout 170 mb run --env krn env KRN_TARGET=avx512 python krn/krn.py/examples/working/contracts/language/07_python_in_kernels.py` exits 0 and prints one line per construct (the path reads `examples/working/contracts/language/...` after #tooling-example-folders); `T kt/examples -k 07_python_in_kernels` passes. Failure case: editing one expected number makes the example exit non-zero with an `AssertionError` naming the construct.

### [~] Project scope {#language-constraints}
Depends: #module-extensions
Refs: 101

**Do.** Support Python 3.14 and 3.14t on admitted macOS and Linux configurations, add each newer released minor after compatibility checks, and keep private internals, frozen values and no CLI; a claim exists only where a test runs. Measured: `requires-python = ">=3.14,<3.15"`, classifiers name 3.14 only, and no free-threaded environment exists in `mb.toml`; the code already reads `sys._is_gil_enabled()` in `runtime/runtime.py` and `compiler/debug.py`.
**Needs.** `pyproject.toml` (`requires-python`, classifiers, `[project.scripts]` absent), `AGENTS.md` rules (no CLI, frozen dataclasses, no pydantic, macOS and Linux only), `runtime/runtime.py` `SPIN_NS`, root `mb.toml` `[envs.krn]` (owned by the tooling feature).
**Deliver.**
- `tests/test_project_scope.py` (new, device-free): `ADMITTED = ("3.14",)` is the single list; the test asserts `requires-python` upper bound is the next minor after the last admitted one, one classifier per admitted minor, no `[project.scripts]` or `console_scripts` entry, no `win32` marker or `platform.system() == "Windows"` branch in `src` and `tests`, and no import of `pydantic`, `argparse` or `cyclopts` under `src/krn`.
- Free-threaded build: a test marked `free_threaded` that runs only when `not sys._is_gil_enabled()` and executes one CPU saxpy plus `import krn`; the 3.14t claim in `README.md` is added only after the tooling feature provides a `krn` environment on `python3.14t` and that test has passed there. Until then `CHANGELOG.md` states "3.14t: untested".
**Check.** `T kt/test_project_scope.py` passes. Failure case: adding `[project.scripts] krn = "krn.cli:main"` to a scratch copy of `pyproject.toml` fails the no-CLI row (the test parametrizes the path so it can read the scratch file).

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; two readers). Examples: 137:96-99 (kernel with undefined annotation Nope launched: CaptureError with its position and the name asserted; no NameError); 137:120 (name under TYPE_CHECKING resolves on the launch path); 156:58 (refused helper asserts "undefined name Nope" for Vector[Nope] at launch), 156:77-82. Not shown: The launch path reports CaptureError, not NameError, on both devices. Unshown: Kernel.explain (not a launch path), the emulator (not evidence), a struct or Const forward reference in a first-parameter annotation (in no example).

### [x] Deferred annotations {#api-annotations}
Refs: 147

**Do.** Resolve deferred annotations at the capture or specialization boundary, preserving forward references and source-mapped failures for unresolved names. Python 3.14 evaluates annotations lazily (PEP 649/749); kernel files are read with `ast` and never imported, so capture already sees annotations as source. Done when its two children are done.
**Needs.** `compiler/source.py` `Module.resolve`, `evaluate`, `sketch_dtype`; `frontend/kernel.py` `Kernel._inspect`; `runtime/runtime.py` (`self.parameters = tuple(inspect.signature(kernel.fn).parameters)` at L469, `self._signature = inspect.signature(fn)` at L854); `emulator/emulate.py` L1023; `exceptions/device_safe.py` L101 (already uses `annotation_format=Format.FORWARDREF`); `runtime/settings.py` L317 (`get_type_hints(struct)`).
**Deliver.** Nothing of its own.
**Check.** The checks of the children.

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; two readers). Examples: 137:102-106 (string annotation "Vector[Missing]" refused at its quoted position, with the name); 137:99 (position of Nope); 137:116-120 (forward alias and TYPE_CHECKING name resolve); 156:74 (forward alias Elt = T.f32 resolves to [2, 3, 4]); 156:58 (fragment assert). Not shown: Forward references, aliases, TYPE_CHECKING names and source positions are asserted on both devices. Unshown Deliver-only detail: the separate "is not a number type" and "unsupported annotation" messages.

#### [~] Host launch path {#lang-annotations-host}
Depends: #num-layout-scope #api-exports
Refs: 147

**Do.** No host launch path evaluates a kernel's annotations eagerly: an annotation naming something not yet defined, or visible only to a type checker, must reach capture, which reports it with the user's file and line. Measured: a kernel whose parameter is annotated `Nope` captures with `unsupported annotation Nope` but launches with a bare `NameError: name 'Nope' is not defined`, raised by `inspect.signature` before capture runs.
**Needs.** `frontend/kernel.py` L47, `runtime/runtime.py` L469 and L854, `emulator/emulate.py` L1023, `runtime/settings.py` L317, `annotationlib.Format.FORWARDREF`.
**Deliver.** The four `inspect.signature(...)` calls pass `annotation_format=Format.FORWARDREF` (the names of the parameters are all they need); `Kernel._inspect` treats a `ForwardRef` first annotation as "no configuration struct"; `settings.py` L317 reads the hints through `annotationlib.get_annotations(struct, format=Format.FORWARDREF)` and skips unresolved ones with the dataclass field names. `tests/frontend/test_annotations.py` (new, local files written to `tmp_path` and imported).
**Check.** `T kt/frontend/test_annotations.py -k host` passes: a kernel annotated `Vector[Nope]` raises `CaptureError` that mentions `Nope` with the file, line and column of the annotation when it is launched (not `NameError`); the same kernel launched through the emulator and through `Kernel.explain` behaves the same; a kernel whose first parameter is annotated with a class defined later in the file launches. Failure case: restoring the plain `inspect.signature(self.fn)` makes the first row raise `NameError`.

#### [~] Capture-side names {#lang-annotations-capture}
Refs: 147

**Do.** Make capture resolve forward references and user-file aliases, and map every failure to the annotation's own source position. Measured: `x: Vector[Elt]` with `Elt = f32` defined after the kernel fails with the generic `unsupported annotation Elt`; a string annotation `"Matrix[f32] | None"` fails at `1:1` (the position of the parsed string, not of the annotation); the message never says the name is undefined.
**Needs.** `compiler/source.py` `Module.resolve` (the `ast.Constant(str)` case parses the string with fresh positions), `evaluate` (`eval` against `Module.names`, which holds only `krn` imports), `sketch_dtype` (wraps every failure into `unsupported annotation`), `Module.defs`.
**Deliver.**
- A string annotation's parsed tree gets the position of the string literal (`ast.copy_location` over the tree plus the offset), so a failure points into the user's file.
- `Module.aliases`: top-level `Name = <expr>` and `type Name = <expr>` whose right side is a type expression; `resolve` looks a name up in them when it is not a `krn` import, a parameter type or a struct, recursively with a cycle check, so forward references to aliases work as Python 3.14 allows.
- The failure messages separate causes: `` undefined name `Nope` in an annotation `` (nothing of that name in the file or the `krn` imports), `` `Foo` is not a number type `` , and `unsupported annotation` only for forms capture does not understand.
- `Module._package_names` also reads the imports inside a top-level `if TYPE_CHECKING:` block (today only the module body is scanned, so a `from krn import Matrix` placed there leaves `Matrix` unknown to capture, verified); annotations are resolved from source, so a name that exists only for type checkers is exactly what capture needs.
- Rows in `tests/frontend/test_annotations.py`.
**Check.** `T kt/frontend/test_annotations.py kt/compiler/test_capture.py` pass: the alias after the kernel captures; `Matrix` imported under `if TYPE_CHECKING:` resolves; the string annotation `"Vector[Nope]"` reports the line and column of the string; a cycle `A = B; B = A` raises an error naming both. Failure case: `Vector[Nope]` raises `CaptureError` matching `undefined name` with `Nope`.

### [ ] Kernels across notebook cells {#lang-notebook-names}
Depends: #lang-annotations-capture

Added 2026-11-07 by the manager, from the notebook examples. The owner wants some examples to be notebooks ("some examples, if they need, they can be written as notebooks").

Capture reads a kernel's names from the source text of its own module. In Jupyter, every cell is its own module (IPython registers its text in linecache, which `Module.read` reads when no file exists, as of the 2026-11-07 fix). So a struct, an alias or a `from krn import ...` that a kernel uses must sit in the kernel's own cell, and the example notebooks say so.

**Do.**
- Resolve a name that the kernel's own text does not define by its value, through the kernel function's `__globals__`.
- A `@struct` class, or a `@kernel`/helper function, is found by value and read from its own cell or file. `lookup` already does this for functions it knows; extend it to classes and aliases.
- A plain module-level value keeps today's rule: it is module state, not part of the capture key.
- The capture key gains the digests of every cell the kernel read from.

**Check.**
- A notebook defines a `@struct` in one cell, its kernel in a later cell, and `from krn import ...` in the first cell. It executes through nbclient and matches NumPy.
- Redefining the struct in a new cell recaptures the kernel.
- The same split across two files with an absolute import captures too.

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; all 105 examples exit 0 on apple_m4 and neon). Examples: 145_language_factor_kernels_into_helper_functions.py:105, 113, 119, 126 (krn.itertools `groupby`, `pairwise` and `windowed` in kernels, asserted against itertools and NumPy); 410_threads_hash_keys_with_hashlib.py:55, 61-62, 73-74 (krn.hashlib `splitmix64` and `combine` in kernels, asserted against a Python oracle and for chain stability). Not shown by an example: Accepting the two modules the examples use. Not exampled: the INVENTORY table, the refusal of `itertools.product` in a kernel with a krn.itertools hint, and kernel names from krn.functools and krn.collections (no example calls krn.functools).

### [~] Standard modules {#module-standard}
Depends: #control-loop-else #api-capture-effects
Refs: 7, 8

**Do.** Inventory `krn.itertools`, `krn.functools`, `krn.operator`, `krn.hashlib` and the collection exports, retain every implemented name, and record each unsupported kernel form with an explained refusal. Measured: `krn.itertools` has 23 kernels and generators (`chunked`, `batched`, `windowed`, `pairwise`, `accumulate`, `running_max`, `running_min`, `groupby`, `chain`, `flatten`, `interleave`, `intersperse`, `ilen`, `take`, `tail`, `first`, `last`, `nth`, `partition`, `drop`, `take_nth`, `second`, `range_right`), `krn.functools` 3 (`min_by`, `max_by`, `count_by`), `krn.hashlib` 6 public hash kernels (`splitmix64`, `combine`, `xxh32`, `xxh64`, `xxh64_bytes`, `murmur3_32`); `krn.operator` does not exist; `krn.collections` exports host hash tables (`Map`, `Set`, `Inserted`, `InsertResult`, `CapacityError`) that a kernel cannot use (`Map cannot be used as a value in a kernel`). The standard `itertools.product`, `islice` and `pairwise` in a kernel `for` fail with the catch-all `only for name in range(...) and for tile in pipelined(...) loops are supported`; `import functools`, `operator`, `hashlib` give `the standard library is not available in a kernel` without saying where the equivalent is.
**Needs.** `itertools.py`, `functools.py`, `hashlib.py`, `collections/__init__.py`, `compiler/capture.py` `stmt_For` (the fallback error), `stdlib_hint`, `Module._package_names` (special-cases `itertools.chain`), `tests/hashlib`, `tests/collections`, `tests/test_public_surface.py`.
**Deliver.**
- `tests/test_standard_modules.py` (new): `INVENTORY = {module: {name: status}}` with status `kernel` (callable in a kernel, with a call row that captures), `host` (`krn.collections.*`), or `unsupported:<reason>` for the standard-library names with no krn counterpart (`itertools.product`, `islice`, `starmap`, `zip_longest`, `functools.reduce`, `partial`, `operator.*`, `hashlib.sha256`); the test fails when a public name of the four modules is missing from the table or a `kernel` name does not capture. No `krn.operator` is created (Proposed: operators are language syntax, and function values only exist for `@kernel` callees); the table records it.
- `stdlib_hint` names the replacement per module: `itertools` -> `krn.itertools (explicit ranges: pairwise(x, start, stop))`, `functools` -> `krn.functools`, `hashlib` -> `krn.hashlib`, `operator` -> `write the operator or pass a @kernel function`, `random`/`time`/`os` -> no equivalent.
- The `for` fallback message lists the supported iterables: `` ... `range`, `reversed`, `zip`, `enumerate`, `items`, `pipelined`, `chunks`, a register sequence, or a generator from `krn.itertools` ``.
- Each `unsupported:` row asserts its message fragment.
**Check.** `T kt/test_standard_modules.py kt/hashlib kt/collections kt/frontend/test_iteration.py` pass. Failure cases: a kernel using `itertools.product` raises a message containing `krn.itertools`; deleting `second` from `itertools.py` fails the inventory test naming it.

### [~] Public exports {#api-private-manifest .contract}
Refs: 7, 8

**Do.** Define public types and exceptions in public modules and keep compiler, runtime and Unicode implementation helpers in `krn._internals` without re-exporting private definitions. Done when its children are done.
**Needs.** The children; `tests/test_public_surface.py`.
**Deliver.** Nothing of its own.
**Check.** The checks of the children.

#### [~] Public definitions {#lang-public-definitions}
Depends: #module-internals
Refs: 7, 8

**Do.** The public exceptions and warnings are defined in `krn.errors`, not re-exported from the compiler. Today `krn.errors` imports `CaptureError`, `PrecisionWarning`, `SettingError`, `TargetError` from `compiler/errors.py` and `PerformanceWarning` from `compiler/performance.py`, and `tests/test_public_surface.py` asserts `krn.errors.TargetError is krn.compiler.errors.TargetError`.
**Needs.** `errors.py`, `compiler/errors.py` (the whole file, about 70 lines: `Span`, `PrecisionWarning`, `CaptureError`, `TargetError`, `SettingError`; `Span` is the type of `CaptureError.span`, so it is public with them), `compiler/performance.py` (`PerformanceWarning`; `warn_once`, `Facts`, `check` stay), the importers (`rg -l 'compiler.errors import|from .errors import|compiler.performance import' krn/krn.py`), `exceptions/` (`KernelError`; owned by the errors feature and left in place).
**Deliver.** The six classes move to `src/krn/errors.py` with their docstrings and `__all__`; `compiler/errors.py` is deleted and `PerformanceWarning` leaves `compiler/performance.py`; every importer, the root `krn/__init__.py` included, is rewritten to `krn.errors` (relative `..errors` inside the compiler); `DEFINED_PRIVATE_FOR_NOW` loses them; the identity assertion in the surface test becomes `krn.errors.TargetError.__module__ == "krn.errors"`.
**Check.** `T kt/test_public_surface.py kt/compiler/test_target_errors.py kt/compiler/test_capture.py` pass, then `T kt` has no new failure against the pre-move baseline; `mb run --env krn python -c "from krn.errors import TargetError, Span; assert TargetError.__module__ == 'krn.errors'"` exits 0. Failure case: `import krn.compiler.errors` raises `ModuleNotFoundError`.

#### [~] Export manifest {#api-export-list .contract}
Depends: #module-internals #lang-public-definitions #api-exports
Refs: 7, 8

**Do.** List the supported root and submodule exports with their defining modules, generate the list from the code, and resolve every exported annotation without a private import.
**Needs.** `tests/test_public_surface.py` (`PUBLIC_MODULES`, a hand-written set that includes `krn.compiler.api`), `src/krn/_internals/spec/build.py` (griffe-based; `cyclopts` is allowed only in maintenance code under `src/krn/_internals/`), `krn/__init__.py` `__all__`, `typing.get_type_hints`, `annotationlib`.
**Deliver.**
- `src/krn/_internals/public_api.py` (new, `cyclopts`): commands `write` (regenerate `tests/public_api.json`), `check` (fail when the file is stale) and `move NAME... --from MODULE --to MODULE` (Proposed; `krn` as a module means the root; rewrites every `from MODULE import NAME` and the dotted uses `MODULE.NAME` across `src`, `tests`, `examples`, `tools` with `ast` positions, and with `--whole` moves every name of a module; used by every module task, so the rewrite is one reviewed command and not hand edits). The manifest maps module to `{name: {kind, defined_in}}` (sorted, stable), with the sections `modules` and, from #lang-reserved-modules, `reserved`.
- `tests/test_public_surface.py` reads the manifest: `PUBLIC_MODULES` is its keys; `test_manifest_is_current`; `test_every_exported_annotation_resolves` (for each function or class, `typing.get_type_hints` succeeds and no resolved class is defined under `PRIVATE_PACKAGES`).
- `krn.compiler.api` leaves the public set.
**Check.** `T kt/test_public_surface.py` passes; `mb run --env krn python krn/krn.py/src/krn/_internals/public_api.py check` exits 0. Failure case: adding a name to `krn/__init__.py` `__all__` without regenerating fails `check` with the missing name.

#### [~] External clients {#api-client-check .verify}
Depends: #api-export-list #lang-module-summaries #lang-debug-module
Refs: 7, 8

**Do.** Compile the documentation and external-client examples using only the allowlisted public API, and reject accidental private or legacy implementation imports.
**Needs.** `tests/test_public_surface.py` (`EXAMPLES` globs `[0-9][0-9]_*/[0-9][0-9]_*.py`, which matches no example today, so its import check is vacuous; #device-example-port fixes the glob), `README.md`, `examples/**/*.md`, the manifest, `../krn.dev/src/content/docs` (separate repository; included when present).
**Deliver.** `tests/test_public_surface.py::test_clients_use_only_the_manifest`: for every example file and every fenced `python` block of the Markdown files, `ast.parse`/`compile`, collect imports, and require each module and each imported name to be in the manifest; names under `PRIVATE_PACKAGES` or `krn._internals` are listed as `private` and `krn.compiler.api` as `legacy`, with the replacement in the message. A second test runs a ten-line external client with `python -I` from an empty temporary directory that imports only manifest names and launches a CPU saxpy.
**Check.** `T kt/test_public_surface.py` passes with every example collected (`-k clients` lists them). Failure case: a temporary example containing `from krn.compiler.api import CPUDevice` fails the test with its line and ``use `krn.debug` or `krn.host.Device` ``.

#### [~] Incomplete exports {#api-stub-honesty .verify}
Refs: 7, 8

**Do.** Classify every root export as a working host API, a captured intrinsic with a lowering, or a placeholder, before withholding or explicitly refusing the incomplete ones such as `from_dlpack`. Measured by probing a kernel for each: `requires` is captured (but its decorator raises on import), `zeros`, `shared_array`, `copy`, `where`, `arange` are captured; `chunks`, `full`, `constant`, `local_array`, `intrinsic`, `ptx`, `amdgcn`, the Apple GPU escape and `ring` are not; `from_dlpack`, `Ring`, `Pending` are classes or functions whose bodies are `todo()`.
**Needs.** `krn/__init__.py` `__all__` (115 names today), `frontend/numerics.py` `todo()` (raises `NotImplementedError("API sketch: signatures only")` without saying which API), `compiler/capture.py` `INTRINSICS` and the `call_*` handlers, `Module._package_names`.
**Deliver.**
- `tests/test_exports_honesty.py` (new): `CLASSIFICATION = {name: Status}`, one row per root export, with `Status` a `StrEnum` (`HOST`, `CAPTURED`, `PLACEHOLDER`). `HOST` covers classes, namespaces and host functions that work: the test checks by `ast` that the object's source contains no `todo()` call. `CAPTURED` names have a `todo()` body by design (capture lowers the call, the body never runs); each has a one-line kernel in the table that captures on the CPU target. `PLACEHOLDER` names have neither a working body nor a capture handler, and each raises the explained error when called on the host. The test fails for a root name missing from the table, which is how the next export is forced to classify itself.
- `todo()` names the API: it raises `NotImplementedError(f"{qualname} cannot run on the host: it is a kernel construct (call it inside a @kernel function) or it is not implemented yet")`, with `qualname` taken from the caller's frame code (`sys._getframe(1).f_code.co_qualname`), so no call site changes.
**Check.** `T kt/test_exports_honesty.py` passes with the table filled; the table is the input of #api-dlpack-honesty and #api-exports. Failure case: `full(T.f32, 1.0, 2, 2)` called on the host raises `TypeError` whose text names `full` and the host spelling; a `todo()` body reached on the host raises `NotImplementedError` naming the qualname, and a new export with no table row fails the test naming it.

#### [~] DLPack placeholder {#api-dlpack-honesty}
Depends: #api-stub-honesty
Refs: 40

**Do.** Replace the misleading "wrap a framework tensor without copying" claim of `from_dlpack` with a consistent, explicit unsupported policy and one public behavior check, leaving the exchange implementation to M5 (DLPack, ownership and streams).
**Needs.** `frontend/memory.py` `from_dlpack` and `SupportsDLPack` (the docstring says it wraps without copying; the body is `todo()`), the DLPack specification of the brief (`__dlpack__`, `__dlpack_device__`, stream and ownership rules), `#framework-memory` (DLPack exchange, 04-primitives/framework-interop.md) and the lifetime and stream verification in 15-backends-bindings/hardware.md.
**Deliver.** `from_dlpack` raises `NotImplementedError("from_dlpack is not supported yet: DLPack exchange needs the ownership and stream contract of M5 (#framework-memory); copy through numpy with device.to_device(np.asarray(x))")`; the docstring states the same and removes the zero-copy promise; `SupportsDLPack` stays as the protocol of the future signature. `tests/test_exports_honesty.py` classifies it `PLACEHOLDER`.
**Check.** `T kt/test_exports_honesty.py -k dlpack` passes: `from_dlpack(np.zeros(4), T.f32)` raises `NotImplementedError` containing `device.to_device`; `from_dlpack.__doc__` does not contain `without copying`. Failure case: a docstring that promises zero copy fails the second assertion.

### [x] Decided: Root namespace {#lang-decision-root-namespace .decision}

The root `krn` namespace keeps only the kernel core (kernel, struct, Const, AUTO, items, sum, Kernel, geometry types, Vector, Matrix, Tensor, T); everything else moves to its module (`from krn.groups import warp`, `from krn.atomics import atomic`, `from krn.memory import zeros`) with no aliases. Taken by the manager on 2026-11-05 under the owner's rule to decide details while building; the owner may reverse it at the milestone review.

### [x] Decided: Overlap {#lang-decision-overlap .decision}

A launch in which a written argument overlaps another argument is rejected with a TypeError naming both; a read-only buffer is rejected for a written argument. Taken by the manager on 2026-11-05 under the owner's rule to decide details while building; the owner may reverse it at the milestone review.
