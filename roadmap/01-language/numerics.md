## [~] krn.configure — Numerical requirements {#numerics}
Gate: Owner discussion before changes to arithmetic or defaults.
Files: src/krn/compiler/contract.py (new), src/krn/compiler/arithmetic_spec.py (new), src/krn/compiler/envelope.py (new), src/krn/compiler/invariance.py (new), src/krn/compiler/resolve.py (new), src/krn/compiler/heuristics.py, src/krn/compiler/numerics.py, src/krn/compiler/ir.py, src/krn/compiler/capture.py, src/krn/_internals/nvvm/ (the NVVM printer), src/krn/compiler/validity.py, src/krn/compiler/errors.py, src/krn/emulator/emulate.py, src/krn/emulator/reduction.py, src/krn/emulator/checked.py (new), src/krn/runtime/settings.py, src/krn/runtime/runtime.py, src/krn/lib/lib.py, src/krn/lib/lib_cublaslt.py, src/krn/lib/lib_ours.py, src/krn/lib/lib_host.py, src/krn/lib/lib_blas.py, src/krn/lib/lib_accelerate.py, src/krn/lib/lib_mps.py, src/krn/backends/cuda_python.py, src/krn/cache/tuning.py, src/krn/dispatch/overloads.py, src/krn/math/__init__.py, src/krn/frontend/numerics.py, src/krn/facts/fast_math.py, src/krn/facts/targets.py, src/krn/facts/portability.py (new), src/krn/facts/opacity.py (new), src/krn/errors.py, src/krn/__init__.py, src/krn/frontend/tile.py, src/krn/frontend/tensor.py, pyproject.toml, tests/numerics/ (new folder), tests/compiler/, tests/emulator/, tests/fast/, tests/facts/, tests/frontend/, tests/lib/, tests/runtime/, tests/test_public_surface.py, tests/helpers/compare.py (new), tests/helpers/reference.py (new), README.md, CHANGELOG.md

Feature summary: every launch runs under one frozen numerical contract. Native is the default; repeatable and portable are explicit requests that are satisfied or refused with an explained error, and the contract is carried on the IR, keyed into dispatch and caches, and reported back as the realized algorithm and guarantee. Scalar integer arithmetic is checked with Python semantics (floor `//` and `%`, `OverflowError`, `ZeroDivisionError`, `ValueError`), arithmetic reductions return the operand's dtype with an independent accumulator (f32 for narrow floats; owner, 2026-11-09), an empty mean raises instead of storing NaN, and accuracy, subnormal and opaque-instruction facts are structured data instead of prose.

The plan wins over the code in six places that this feature changes (details in the tasks): signed `//` and `%` are refused at capture (`Builder.operate`) and constant-folded integer `//` and `%` truncate toward zero; all integer arithmetic wraps (`wrap` in `emulate.py`, and the lowering helpers that return 0 for a zero divisor or an oversized shift) and explicit conversion keeps low bits; an empty mean stores NaN (`tests/compiler/test_mean.py`, the NVVM printer's `reduce`, `emulate.reduce_valid`); the scalar `sum(..., acc=)` fold widens product operands before multiplying (`Builder.fold_term`); the f32 cuBLASLt default is `COMPUTE_32F_PEDANTIC` (`lib_cublaslt._FORMATS`); and the emulator seeds float sums with `+0.0` (`emulate.initial`), which turns a sum of negative zeros into `+0.0` where the device lowerings keep `-0.0`.

Shared files. Each has one owner that creates it; the tasks after it extend it and carry an explicit `Depends:` on the previous one, so no two tasks edit a file at once (`compiler/capture.py` is the one exception, below). The new modules keep the types apart: `compiler/contract.py` (owner `config-flat`: the two enums; then `num-ir`: `NumericContract`; then `num-config-snapshot`: `NumericContract.of`), `compiler/arithmetic_spec.py` (owner `acc-family-contract`; then `num-fma`, `num-native`), `compiler/envelope.py` (owner `num-repeatable`; then `num-config-envelope`), `compiler/invariance.py` (owner `num-invariance-claims`; then `num-layout-scope`), `compiler/resolve.py` (owner `num-config-override`; then `num-effective-arithmetic`), `facts/portability.py` (owner `num-portable`; then `num-config-portable`), `tests/helpers/compare.py` (owner `num-emulator-exact`; then `num-emulator-bulk`, `num-case-solver`), `tests/numerics/promises.py` (owner `num-case-table`), `tests/compiler/test_checked_arithmetic.py` (owner `num-divzero-capture`; then `num-divzero-lowering`, `num-divzero-cases`, `num-divzero-wrapping`). Serialized chains: `emulator/emulate.py` by `num-padding-case`, `num-divzero-oracle`, `num-zero-box`, `num-zero-dynamic`; the NVVM printer by `num-zero-dynamic`, `num-divzero-lowering`, `num-divzero-wrapping`, `num-softmax-nonfinite`; `runtime/runtime.py` by `num-zero`, `num-layout-scope`; `compiler/errors.py` with `src/krn/errors.py` by `num-divzero-capture`, `num-layout-scope`; `frontend/tile.py` and `frontend/tensor.py` by `num-zero`, `acc-defaults-surface`, `num-zero-dynamic`, `num-softmax-nonfinite`; `lib/lib.py` and `lib/lib_cublaslt.py` by `num-dispatch`, `num-config-override`, `num-native-mapping`, `num-config-envelope`, `num-effective-arithmetic`, `num-native-partials`; `compiler/numerics.py` by `num-repeatable`, `num-invariance-claims`, `num-denormals`, `num-config-portable`; `src/krn/__init__.py` by `config-flat`, `num-config-portable`; `compiler/ir.py` by `num-ir`, `num-zero-dynamic` (one comment), `num-divzero-wrapping`; `README.md` and `CHANGELOG.md` only by `num-docs`. `compiler/capture.py` is edited in separate functions by `num-divzero-capture` (operators, folds, conversions), `acc-defaults-capture` (`Builder.reduction`), `num-product-boundary` (`Builder.fold`), `num-softmax-nonfinite` (the normalizing cases) and one added line in `num-config-snapshot`; merge them in that order.

Lanes. These run at the same time because they own disjoint files; tasks inside a lane run in order. (1) Settings and contract: `config-flat`, `num-ir`, `num-config-snapshot`, then `num-repeatable`, `num-invariance-claims`, `num-denormals`, `num-portable`, `num-config-portable`, `num-tiling-case`. (2) Checked integers: `num-padding-case`, `num-divzero-oracle`, `num-divzero-capture`; `num-divzero-lowering`, `num-divzero-cases`, `num-divzero-wrapping` follow once the error transport and lane 3 allow. (3) Empty mean: `num-zero`, then `num-zero-box` (after lane 2's oracle), then `num-zero-dynamic`. (4) Accuracy: `accuracy-contracts` and `accuracy-oracle` together, then `accuracy-tests`. (5) Test infrastructure and facts, all independent: `num-scope-order`, `num-shape-case` (after claims), `num-opaque`, `num-emulator-exact` then `num-emulator-bulk`, `num-case-table`. (6) Arithmetic records, after `num-ir`: `acc-family-contract`, `num-fma`, `num-native` in a row. (6b) Reductions in `capture.py`, after `num-ir`: `acc-defaults-capture` and `num-product-boundary` in different functions, then `acc-defaults-surface` (after `num-zero`) and `num-softmax-nonfinite`. (7) Library, after `num-ir` and `num-config-snapshot`: `num-dispatch`, `num-config-override`, `num-native-mapping`, `num-config-envelope`, `num-effective-arithmetic`, `num-native-partials`, with `num-layout-scope` and `num-docs` running last in their own files.

Docs. `README.md` and `CHANGELOG.md` are updated by the tasks that change behavior (`num-scalars`, `acc-defaults`); the public pages in `../krn.dev` (its own repository) are updated by the manager after review.

Commands. Every check runs from `/Users/pedro/Developer/projects`; `T` below stands for `mb run --env krn python -m pytest -q -p no:cacheprovider --no-cov`. CUDA rows run on the RTX 5080 host through `KRN_HARDWARE=1` and `-m hardware --require-hardware`; Apple GPU rows wait for the Apple GPU backend (Mojo); every other check is device free.

### [x] Define the promises {#num-scope .contract}
Refs: 1, 2, 3

**Do.** Keep four concerns as four separate pieces of code and tests: arithmetic semantics (the IR and the emulator), accuracy (`krn.facts.fast_math`), reproducibility (`krn.compiler.contract`) and implementation strategy (`Decisions` and `lib.Dispatcher`). The group is done when its children are done.

```python
# Same float64 operands; only the addition order changes.
a, b, c = 1e16, -1e16, 1.0
left = (a + b) + c   # 1.0
right = a + (b + c)  # 0.0
```

**Needs.** The children below.

**Deliver.** Nothing of its own; the written-order test is `#num-scope-order`.

**Check.** The checks of its children.

#### [x] Native default {#decision-native .decision}
Refs: 1, 2, 3

Owner decision. Explicit repeatable and portable requests must be satisfied or refused; neither promises every device or shape.

#### [x] Written-order test {#num-scope-order}
Refs: 1, 2, 3

**Do.** Make the associativity example a tested promise: the kernel's written evaluation order is the order that runs.

**Needs.** `tests/compiler/test_numerics.py` `strict_programs` (the f32 `(a + b) + c` case), `compiler.numerics.float64_refusal`, `tests/conftest.py` `build_kernel`.

**Deliver.** `tests/numerics/test_scope.py` (new): the example as an f64 kernel `out[0] = (a + b) + c; out[1] = a + (b + c)`. The folder's empty `tests/numerics/__init__.py` comes from `#config-flat`; every module in the folder has a unique name, so the tests also run without it.

**Check.** `T krn/krn.py/tests/numerics/test_scope.py`: the CPU backend (`avx512`) gives `[1.0, 0.0]`. Failure: capturing the same kernel for `apple_m4` raises `TargetError` naming `f64`.

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; two readers). Examples: 261:42 (float32 written orders (a + b) + c and a + (b + c) give [1.0, 0.0] on each device); 267:53 (Apple GPU refuses f64 by name, asserted), 267:59 (neon float64 orders give [1.0, 0.0]). Not shown: The written order is asserted on both devices. Silo-pending: the avx512 and NVIDIA lanes.

#### [~] Native policy {#num-native}
Depends: #num-ir #acc-family-contract #num-fma
Refs: 1, 2, 3, 265, 268

**Do.** Make native the only default: for each operation and backend, preserve the documented routine's normal arithmetic unless the caller supplies a stronger requirement. Publish, for every captured kernel, what the native path does: the input conversion, the compute and accumulator format and the output conversion of each reduction and matrix product. Native permits a routine-defined reduction order and promises no hardware- or shape-invariant bits.

**Needs.**
- `compiler/heuristics.py` `Decisions.numerics` (today `Choice((), "strict arithmetic; explicit calls only")`) and `Decisions.rows()`, which `Kernel.explain` prints.
- `compiler/numerics.py` `explain` and `describe`.
- `ir.Reduce`, `ir.Accumulate`, and `ArithmeticSpec` from `#acc-family-contract`.
- `Numerics.reproducibility` from `#config-flat`.

**Deliver.**
- `native_policy(kernel, target) -> tuple[ArithmeticSpec, ...]` in `compiler/arithmetic_spec.py`, one record per reduction and matrix product (contraction from `CONTRACTION`), called from `decide()` in `compiler/heuristics.py` so `Decisions.numerics` lists them.
- A docstring on `Reproducibility.NATIVE` stating the two non-promises.
- `tests/numerics/test_native.py` (new).

**Check.** `T krn/krn.py/tests/numerics/test_native.py`: capture `tests/kernels/ragged.py` `row_sum` for `sm_90a`; `decide(ir, target, Settings()).rows()` has a `numerics` row containing `native` and `reduction: input f32, accumulate f32, output f32, order routine`. Failure: `Settings(numerics=Numerics(reproducibility="exact"))` raises `SettingError` naming `numerics.reproducibility`.

#### [~] Repeatable policy {#num-repeatable}
Depends: #num-ir #num-config-snapshot
Refs: 1, 2, 3

**Do.** Define `Reproducibility.REPEATABLE` as identical output bits for identical input bits under a declared `Envelope`, and refuse the constructs that break it at emit time.

**Needs.**
- `lib.Determinism.STABLE` (becomes the library face of repeatable; `lib_cublaslt.Plan` already restricts the reduction scheme to `NONE` under it).
- `Decisions.lanes` (the lane count a tile reduction's order may depend on).
- `ir.Atomic` with `AtomicOp.ADD` or `SUB` on a float dtype.
- `compiler/numerics.expressions`.

**Deliver.**
- `compiler/envelope.py` (new) `Envelope`: frozen dataclass with algorithm, target, compiler/driver/library versions, workspace bytes, stream assumption, launch settings (threads, lanes) and pinned tuning, plus `key` and `to_json`. Collecting the live values is `#num-config-envelope`.
- `compiler/numerics.py` `check_repeatable(kernel, target)` called from `check`: a float `Atomic` ADD or SUB is refused because its completion order is unspecified.
- `tests/numerics/test_repeatable.py` (new).

**Check.** `T krn/krn.py/tests/numerics/test_repeatable.py`: under `reproducibility=REPEATABLE` a kernel doing `atomic.add(out, 0, x[i])` on f32 raises `TargetError` naming atomic add, the target, and the alternative (ordered segmentation or a reproducible accumulator); the same kernel on u32 captures and emits; under NATIVE the f32 kernel emits.

#### [~] Portable policy {#num-portable}
Depends: #num-ir #num-denormals
Refs: 1, 2, 3

**Do.** Define `Reproducibility.PORTABLE` as identical bits across a named target, operation and dtype set, backed by a table of what is portable today. An unmet request raises an explained error; "best effort" appears only as a diagnostic.

**Needs.**
- `Target.denormal_flushes` (`facts/targets.py`).
- The strict numeric options (`compile_options.STRICT_CUDA`: `ftz=False`, `fma=False`, `prec_div=True` for libNVVM, and no `contract` or fast-math flag in the IR of any backend), whose per-backend contraction control `#num-fma` records.
- `ir.Op` and `ir.Fn`.

**Deliver.** `src/krn/facts/portability.py` (new): `PortableEntry(operation, dtypes, source)` with `covers(dtype, target) -> bool` true when the dtype is listed, the target has measured denormal data (`denormal_flushes is not None`) and the operation is not in it. Entries: IEEE add, sub, mul, div, sqrt, fma, neg, abs, comparisons, NaN-propagating minimum and maximum, round-to-nearest-even conversions among f16, bf16, f32, f64, and checked integer arithmetic. Not portable: transcendental `Fn`, `rsqrt`, every `fast.*`, tensor-core `Accumulate`, float atomics, and reductions until `#reduce-canonical`. Rule recorded in the module docstring: NaN payload and sign are unspecified, signed zero is exact.

**Check.** `T krn/krn.py/tests/facts/test_portability.py` (new): `PORTABLE["add"].covers(f32, Target.of("avx512"))` and `covers(f32, Target.of("sm_90a"))` are true; `covers(f32, Target.of("apple_m4"))` is false because Apple flushes subnormal add; `"exp"` is absent; `covers(f32, Target.of("gfx942"))` is false while AMD flush data is `None`.

#### [~] Name allowed changes {#num-invariance}

**Do.** Make each invariance claim separate: batching (`BATCH`), layout (`LAYOUT`), tiling (`TILING`), partitioning (`PARTITION`) and software upgrades (`SOFTWARE`). A claim preserves the same logical inputs and output; changing the reduction length generally changes the problem, so no claim covers it. The definitions are the docstrings of the `Invariance` members that `#config-flat` creates; the registry and the check are `#num-invariance-claims`; the two cases below test them. The group is done when its three children are.

**Check.** `T krn/krn.py/tests/numerics/test_invariance.py krn/krn.py/tests/numerics/test_batch_case.py krn/krn.py/tests/numerics/test_padding_case.py`.

##### [x] Invariance claims {#num-invariance-claims}
Depends: #num-ir #num-config-snapshot #num-repeatable
Refs: 1, 2, 3

**Do.** Record which invariances each operation claims and refuse a request the kernel's operations cannot keep.

**Needs.** `Invariance` from `#config-flat`; `compiler/numerics.check`; `ir.Op`, `ir.Fn`, `ir.Reduction`.

**Deliver.**
- `compiler/invariance.py` (new) `INVARIANT: Mapping[Op | Fn | Reduction, Invariance]`. Today: elementwise IEEE operations claim all five flags; `Reduction.MAX` and `MIN` claim all five; `SUM`, `PROD`, `MEAN` and matrix `Accumulate` claim none because their order is routine-defined.
- `compiler/numerics.py` `check_invariance(kernel, target)`: the requested flags must be a subset of the intersection over the kernel's operations, else `TargetError` naming the operation, the missing flag and the feature that would add it (`#reduce-canonical` for sums).
- `tests/numerics/test_invariance.py` (new).

**Check.** `T krn/krn.py/tests/numerics/test_invariance.py`: an elementwise f32 add kernel under `invariance=TILING | BATCH` emits; `row_sum` under `invariance=TILING` raises `TargetError` mentioning `sum`; a kernel mixing add and `row_sum` is limited by `row_sum`.

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; all 105 examples exit 0 on apple_m4 and neon). Examples: 215_numerics_request_reproducible_sums.py:111-112 (tiling invariance refused before launch for a sum, with message fragment `keeps no invariance`, and zero output asserted in refused() at 68-69), 117-130 (portable sets naming another card, this card, and no set refused by name); 452_threads_portable_sum_is_bitwise_across_widths.py:66-76 (portable canonical sum refused by name exactly where canonical_refusal says so, asserted both ways, and equal bits across widths at 79-81 where admitted).

##### [x] Batch case {#num-shape-case}
Depends: #num-invariance-claims
Refs: 1, 2, 3

**Do.** Test that one row alone and the same row inside a larger batch give identical bits where the registry of `#num-invariance-claims` says an operation claims `BATCH`, preserving the row's operands, reduction dimension and output mapping. Where the registry makes no claim (`SUM`, `PROD`, `MEAN`), the test asserts the refusal and compares nothing.

**Needs.** `tests/kernels/ragged.py` `row_max`, `row_sum` and an elementwise kernel; `INVARIANT` and `check_invariance` from `#num-invariance-claims`; `Tiles` launch; compare bits with `np.array_equal` on `.view(np.uint32)`.

**Deliver.** `tests/numerics/test_batch_case.py` (new): data of shape (1, n) versus (8, n) row 3, on each backend separately, the CPU backend and cuda-python under `-m hardware` (each backend must be invariant with itself). Rows whose operation claims `BATCH` are compared; `row_sum` is only checked for the refusal.

**Check.** `T krn/krn.py/tests/numerics/test_batch_case.py`: for n = 11 and 1000 random f32 rows, the elementwise result and `row_max` bits match between batch sizes 1 and 8 on each backend, and `invariance=BATCH` on `row_sum` raises `TargetError` naming `sum`. Failure: the same `row_max` comparison on a row cut to n-1 elements differs on data whose maximum is the last element, which proves the comparison can fail and that a different reduction length is a different problem.

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; two readers). Examples: 227_numerics_one_row_alone_and_inside_a_batch_agree.py:97-104 (elementwise row 3 alone equals row 3 of an 8-row batch, 11 columns, bit equal, asserted at 103); 227:106-111 (row maximum alone equals batch, asserted at 110); 227:113-116 (row maximum tiled 16 and 32 agree, asserted at 115); 227:126-136 (the 3-lane maximum 3.0 differs from the 4-lane 9.0, asserted at 130, so the comparison can fail); 227:138-143 with 83 (BATCH and TILING requests on `row_sum` refused with "keeps no invariance"; output untouched at 143); 215_numerics_request_reproducible_sums.py:111 with the `refused` helper at 63-71 (TILING request on `row_sum` refused, "keeps no invariance", out zero; apple_m4 and neon) Not shown: 227 carries the bit claims and 215 carries the refusal clause, both on both devices. Unshown: n = 1000 random rows (the Check; 227 uses one seeded batch of 8 rows of 11); the PROD and MEAN refusals that the Do names (only SUM is refused in the examples); the cuda-python backend (silo); the refusal naming `sum` (the fragment asserted is "keeps no invariance").

##### [x] Padding case {#num-padding-case}
Refs: 1, 2, 3

**Do.** Mask extra lanes by validity; specify NaNs and signed zero; never assume that adding numeric zero preserves every bit (`-0.0 + 0.0` is `+0.0`). Make the emulator agree with the device lowering. Today a ragged `row_sum` of three `-0.0` is `-0.0` in the lowered kernel (the first valid lane seeds the sum) and `+0.0` on the emulator, because `emulate.initial` seeds float sums with `0`.

**Needs.** `emulator/emulate.py` `initial`, `reduce_valid`; the NVVM printer's `reduce` (the device rule: first valid lane seeds, no valid lane gives `+0.0`); `tests/kernels/ragged.py`.

**Deliver.**
- `emulate.reduce_valid`: sum and product of a row with at least one valid lane seed from the identity `-0.0` (sum) or `1` (product) so `-0.0` survives, and a row with no valid lane gives `+0.0`; the rule goes in the docstring.
- `tests/numerics/test_padding_case.py` (new): sum, product, max and min over ragged tiles containing `-0.0`, NaN, `+inf` and `-inf`; NaN compares as a class (payload and sign unspecified), signed zero compares exactly.

**Check.** `T krn/krn.py/tests/numerics/test_padding_case.py`: `row_sum` of `np.full((2, 3), -0.0, np.float32)` has the sign bit set on the emulator and, under `-m hardware`, on the cuda-python backend (fails today on the emulator); a NaN among the valid lanes gives NaN; a ragged `max` is unchanged by padding.

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; two readers). Examples: 232:56-62 ragged row of three -0.0 sums to a negative zero (61): the result starts at -0.0, so a padded reduction that gave +0.0 would fail; 232:64-67 NaN among the valid lanes gives NaN, the next row sums to 6.0 (66); 232:69-73 ragged max ignores the padding (72 == [5, -1]); 210:83-88 rows of 3 lanes in a 16-lane tile: sums 6 and 15, means 2 and 5 (87-88); 210:121-133 300 rows of 11 lanes in a 16-lane tile within the error bounds (132-133); 515:28-31 and 46-54 a row of seven in an 8-lane tile: softmax checked against a float64 reference (54), with the invalid lane ignored by max and sum. Not shown: ACCEPT. Do clauses no example shows: a NaN in an invalid lane (the array has no such lane), the emulator's sign rule and emulator-device agreement (no emulator run here).

### [~] Keep scalar meaning explicit {#num-scalars}
Refs: 1, 32, 4

**Do.** Settle, document and test the scalar rules: written evaluation order and explicit FMA are preserved, integer arithmetic is checked, signed floor division and remainder follow Python, oversized shifts are errors, and NaN, signed zero and subnormal behavior is specified per target. The group is done when its children are.

**Needs.** The six conflicts listed in the feature summary; `compiler/capture.py` `BINOPS`, `FOLDS`, `Builder.operate`.

**Deliver.** The children's code and tests; the README section and the changelog entry are `#num-docs`.

**Check.** `T krn/krn.py/tests/compiler/test_checked_arithmetic.py krn/krn.py/tests/compiler/test_mean.py krn/krn.py/tests/numerics/test_scope.py` pass.

#### [~] Empty mean {#num-zero}
Refs: 1, 32, 4

**Do.** Raise `ZeroDivisionError` before launch when validated host metadata proves a zero reduction extent, without waiting for device-side exception transport.

**Needs.**
- `compiler/validity.py` (`children`, `walk`, `can_be_invalid`) and `ir.Reduce(op=Reduction.MEAN)`, `ir.TileLoad`, `ir.Transpose`, `ir.Dim`.
- `compiler/space.py` `evaluate` and `operand` (they evaluate `Dim` and `Param` on host arguments).
- `runtime/runtime.py` `Specialization.__post_init__` and `SourceLauncher.plan`, shared by the CPU and CUDA launchers.

**Deliver.**
- `validity.py` `empty_mean_extents(kernel) -> tuple[EmptyMean, ...]`: for each mean, the span, the tensor `Dim` of any contributing `TileLoad` that maps to the reduced axis (a `Transpose` swaps the two axes, a squeezed slice has no tile axis), and the `Dim`s of the axes that give the logical rows. A zero extent on any contributing load proves the valid interval empty, because elementwise operations intersect intervals.
- `Specialization.empty_means`, computed once; `SourceLauncher.plan` checks it against the arguments and raises `ZeroDivisionError(f"{span}: mean over an empty axis: {tensor}.shape[{axis}] is 0")` when the reduced extent is 0 and every row extent is at least 1 (with no logical row there is nothing to evaluate). The emulator (`emulate.py`, owned by the serialized chain in the shared-files paragraph) gets its raise in `#num-zero-dynamic`.
- The docstring of `Tile.mean` and `Tensor.mean` says a proven-empty axis raises and a dynamically empty row is `#num-zero-dynamic`'s case (edit the `mean` docstrings of `Tile` and `Tensor` in `src/krn/frontend/tile.py` and `src/krn/frontend/tensor.py`). Dynamic emptiness stays NaN until `#num-zero-dynamic`.

**Check.** `T krn/krn.py/tests/compiler/test_mean.py`: a new test launches `ragged.mean_row` (cols=16) on `np.zeros((5, 0), np.float32)` with the output prefilled with -7 and gets `ZeroDivisionError` matching `mean over an empty axis`, with the output untouched; `(5, 11)` still gives the mean; `(0, 7)` raises nothing (no logical row). Launchers only: the emulator case joins in `#num-zero-dynamic`.

#### [-] Valid boxes in the emulator {#num-zero-box}
Depends: #num-zero
Refs: 1, 32, 4

**Do.** Give the emulator the per-axis valid interval (a box) that the NVVM printer computes, so it can tell "this row exists but has no valid lane along the reduced axis" from "this row is padding". Behavior preserving; no test expectation changes.

**Needs.** `emulator/emulate.py`: `tile_valid`, `reduce_valid`, `any_valid`, `PythonEmitter.valid`, `valid_TileLoad`, `valid_Transpose`, `valid_Var`, `valid_Reduce`, `valid_elementwise`. The model is the NVVM printer's `box`, `box_TileLoad`, `box_Transpose`, `box_Reduce`, `box_elementwise` and `meet`; every mask a tile can have is such a box, because loads are rectangles and operations intersect them.

**Deliver.** A `Box` (tuple of `(low, high)` per axis) next to `tile_valid` in `emulate.py`, built by the same rules as the NVVM printer's `box` and stored per masked tile variable beside its `__v` array; lane booleans stay derivable from it. Nothing else changes.

**Check.** `T krn/krn.py/tests/compiler/test_validity.py krn/krn.py/tests/compiler/test_mean.py` pass unchanged; a new assertion in `test_validity.py` compares the box of `row_sum`'s operand with the interval the NVVM printer computes for a (5, 11) tensor in an (8, 16) tile. Failure: a deliberately swapped axis in `valid_Transpose` makes the comparison fail.

#### [~] Dynamic empty mean {#num-zero-dynamic}
Depends: #error-records #error-policy #error-raise #num-zero-box #acc-defaults-surface #num-ir
Refs: 1, 32, 4

**Do.** Report a dynamically discovered empty row through the accepted checked-error path at synchronization with its logical row, rather than silently storing NaN, with the same class, message and row on the CPU backend and the GPU backends.

**Semantics (owner decision, Q4).** A mean element is a logical row only when its coordinates on the non-reduced axes lie inside the operand's valid box. A padded row is not a logical row: its mean is an invalid lane (not evaluated, not stored), as for every other reduction (the NVVM printer's `box_Reduce`). A logical row whose reduced interval is empty raises `ZeroDivisionError` through the error records, with the row coordinates as payload. Consequences: `can_be_invalid(Reduce MEAN)` stops being `False`, and output rows past the input tensor are left untouched instead of stored as NaN.

**Needs.**
- The NVVM printer's `reduce` (the mean branch: the existing `rows` test and the `_hi > _lo` count) and `box_Reduce`; `validity.can_be_invalid`.
- The raise lowering that `#error-raise` defines (use it; do not add a second raise path), `exceptions/sites.py` `ErrorSiteTable.add`, and the `ZeroDivisionError` id in `exceptions/table.py` `BUILTINS`.
- `emulate.reduce_valid` and `emulator/reduction.py` (its mean branch), the boxes of `#num-zero-box`.

**Deliver.**
- Mean semantics as stated, in all three places (including the emulator's raise for the host-proven empty axis of `#num-zero`); `box_Reduce` for `MEAN` keeps the non-reduced axes of the operand box and marks the reduced axis `("0", "1")`.
- Payload: the tensor coordinates of the non-reduced axes, from the first contributing `TileLoad` slice starts plus the local index; message `mean over an empty axis at row (r0, ...)`.
- `tests/compiler/test_mean.py`: the three NaN tests become raise tests (an element whose lanes are all past the edge raises; a row past the tensor leaves the output untouched; the fully valid case is unchanged); docstrings of the NVVM printer's `reduce`, `validity.can_be_invalid`, `ir.Reduction.MEAN` (a comment, the only edit to `ir.py` besides `#num-ir` and `#num-divzero-wrapping`) and the docstrings in `src/krn/frontend/tile.py` and `src/krn/frontend/tensor.py` updated.

**Check.** `T krn/krn.py/tests/compiler/test_mean.py`: `ragged.mean_past_edge` on a (5, 11) input raises `ZeroDivisionError` matching `at row (` on the CPU backend after synchronization, with prior writes visible; `ragged.mean_row` on `np.zeros((5, 0))` raises on the emulator too; `ragged.mean_row` with 9 output rows and 5 input rows leaves rows 5 to 8 at -7. CUDA row under `-m hardware`.

#### [~] Division and shifts {#num-divzero .contract}
Refs: 1, 32, 4

**Do.** Implement checked fixed-width arithmetic that raises `OverflowError` on out-of-range integer results or conversions rather than silently wrapping, preserving Python signed floor and remainder and checked division and shift rules.

- i8(127)+i8(1) raises; converting operands to an admitted wider type before addition may produce 128.
- Division by zero raises ZeroDivisionError; -7//3 is -3 and -7%3 is 2; negative shifts raise ValueError.
- Check minimum-signed divided by -1, left-shift range and alignment arithmetic without overflowing the check itself; large right shifts follow signed Python semantics.
- An explicit widening policy chooses a wider type before launch and still refuses values outside that admitted type; wrapping is not an automatic recovery policy.

**Needs.** Exception mapping from `#math-domain-policy`: `OverflowError` for range overflow, `ZeroDivisionError` for division by zero, `ValueError` for an invalid argument. Scope: user-written integer `+ - * // % << >>`, unary `-` and `abs`, integer powers (repeated multiplication), `divmod`, and explicit conversions. Out of scope and documented as such: hardware atomics (they wrap), `Packed` lane arithmetic (wraps inside each lane), `krn.math.add_sat` and its kin, float overflow (`#math-domain-policy`), and `krn.arithmetic.ceildiv` on host Python ints.

**Deliver.** Five children in dependency order; the existing tests that encode wrapping or truncation are changed by the child that changes the behavior (`tests/frontend/test_numbers.py` by `#num-divzero-capture`, `tests/kernels/number_ops.py` by `#num-divzero-lowering`). The README section and the changelog entry are `#num-docs`.

**Check.** `T krn/krn.py/tests/compiler/test_checked_arithmetic.py krn/krn.py/tests/frontend/test_numbers.py`.

##### [-] Checked reference semantics {#num-divzero-oracle}
Depends: #num-padding-case
Refs: 1, 32, 4

**Do.** Give the emulator the language's integer semantics as a reference module, replacing the helpers that truncate and return 0.

**Needs.** `emulator/emulate.py` `wrap`, `divide`, `remainder`, `shift`, `integer_tile`, `PythonEmitter.val_Binary`, `val_Unary`, `val_Cast` (`divide` and `remainder` truncate toward zero while `integer_tile` floors: they already disagree).

**Deliver.**
- `src/krn/emulator/checked.py` (new): `add`, `sub`, `mul`, `neg`, `abs`, `floordiv`, `mod`, `shl`, `shr`, `convert` for a Python int and for numpy tiles (64-bit tiles through Python ints, narrower ones through the next wider numpy type), raising Python's exceptions with one shared message builder that names the operation, dtype and operands.
- Rules: results outside the dtype raise `OverflowError`; zero divisor raises `ZeroDivisionError`; signed minimum divided by -1 raises `OverflowError`; floor division and remainder follow Python (`-7 // 3 == -3`, `-7 % 3 == 2`); negative shift count raises `ValueError`; a left shift whose result does not fit raises `OverflowError`; a right shift by at least the width gives `-1` for a negative signed value and `0` otherwise; a float converted to an integer raises `ValueError` for NaN and `OverflowError` for infinity or out of range.
- `emulate.py` uses it for every integer `Op` and integer `Cast` and for integer `Reduce` SUM and PROD (`REDUCE` and `reduce_valid` fold with `checked.add` and `checked.mul`); `wrap` stays only for packed lanes and the explicit wrapping spelling.

**Check.** `T krn/krn.py/tests/emulator/test_checked.py` (new, hypothesis against Python ints): `checked.add(i8, 127, 1)` raises `OverflowError`, `checked.floordiv(i32, -7, 3) == -3`, `checked.mod(i32, -7, 3) == 2`, `checked.shr(i8, -5, 100) == -1`. Failure: `checked.shl(u8, 1, -1)` raises `ValueError`.

Triage, 2026-11-12: retired. src/krn/emulator is absent, so the emulator premise is gone. The Python-int reference survives in tests/integration/test_integer_forms.py, and num-divzero-cases [~] (numerics.md:299) is the merge target. Rule 28 still requires an independent Python-int oracle, so the reference requirement is not lo….

##### [~] Capture-time semantics {#num-divzero-capture}
Refs: 1, 32, 4

**Do.** Make capture agree with the reference: allow signed `//` and `%`, fold constants with Python semantics, and turn constant failures into capture errors that are also the Python exception class.

**Needs.** `compiler/capture.py`: the refusal in `Builder.operate` (around line 1354), `FOLDS` and the PY_INT branch of `Builder.binary` (it folds `/` as truncation, computes `%` as the truncated remainder (sign of the dividend) and returns `0` for a zero divisor or a shift outside 0..63), `Builder.power`, `Builder.coerce` ("literal ... does not fit"), `Builder.convert` and `wrap` (constants keep low bits today), `call_divmod`; `compiler/errors.py` `CaptureError`; `ir.Op` (`Op.DIV` on integers now means floor division).

**Deliver.**
- Remove the signed `//` and `%` refusal; fold PY_INT with `//` and `%`.
- `compiler/errors.py`: `ConstantOverflowError(CaptureError, OverflowError)`, `ConstantZeroDivisionError(CaptureError, ZeroDivisionError)`, `ConstantShiftError(CaptureError, ValueError)` (Proposed names), used for `1 // 0`, `1 << -1`, out-of-range literals and constant conversions. Export them from `krn.errors`.
- Docstrings: `power` ("wrap by repeated squaring"), `ir.Op`, `convert`, `frontend/numerics.py` `uint`/`sint` ("wrapping arithmetic") and the module docstring; add `__floordiv__`, `__mod__`, `__divmod__`, `__lshift__`, `__rshift__` to `sint`.
- Lowerings write plain wrapping integer operations after the guard (the lowering checks before it operates), with no compiler flag: the NVVM printer adds `nsw` or `nuw` only where a check proved no overflow, and the llvmlite CPU backend does the same in its IR.
- `tests/compiler/test_checked_arithmetic.py` (new; this task owns the file, `#num-divzero-lowering`, `#num-divzero-cases` and `#num-divzero-wrapping` extend it in that order) with the capture-time cases below, and `tests/frontend/test_numbers.py`: the `divmod(x, 3)` refusal row (line 264) becomes a success case with floor results.

**Check.** `T krn/krn.py/tests/compiler/test_checked_arithmetic.py krn/krn.py/tests/frontend/test_numbers.py`: capturing `out[0] = -7 // 3; out[1] = -7 % 3` for i32 gives constants -3 and 2 (today -2 and -1, verified); `1 // 0` raises `ConstantZeroDivisionError` that is both `CaptureError` and `ZeroDivisionError`; `x + 300` with `x: T.u8` raises `ConstantOverflowError` (the literal does not fit); `x // y` on two i32 parameters now captures. Arithmetic on typed constants such as `T.u8(200) + 100` is not folded and is checked at run time by `#num-divzero-lowering`.

##### [-] Checked lowering {#num-divzero-lowering}
Depends: #num-divzero-capture #error-raise #num-ir #num-zero-dynamic
Refs: 1, 32, 4

**Do.** Lower every checked integer operation in the NVVM printer so a failing lane records the error and leaves, with the emulator as the oracle. The llvmlite CPU backend and the Apple GPU backend (Mojo) reuse the same guards when they land.

Where the site lives (manager, 2026-11-06): a checked `Binary` keeps no `RaiseSite`. Capture writes each check as an explicit guard before the operation, `Builder.guard(cond, cls, span, ...)`, which returns an `If` holding an `ir.Raise` with its `RaiseSite` (#error-raise). The guarded operation that follows it is then the plain one. So every backend lowers checks through `emit_Raise` and the structured exits, and the IR grammar gains no checked-operator form. A backend may lower a guard's condition to an overflow intrinsic (`llvm.sadd.with.overflow` and its kin in LLVM IR) as an optimization, with identical results.

**Needs.**
- The NVVM printer's lowering of `Binary`, `Unary` and `Cast`, and its integer helper functions (one per width, called inline).
- The backends: cuda-python now; the llvmlite CPU backend and the Apple GPU backend (Mojo) when they return.
- The raise lowering and error-site registration from `#error-raise` (`ErrorSiteTable.add` with the `Binary` span).

**Deliver.**
- Per-width check helpers built on unsigned arithmetic so the check cannot itself overflow: signed add `((a ^ r) & (b ^ r)) < 0`, unsigned add `r < a`, subtraction likewise, widths under 32 tested against type bounds after computing in 32 bits, 64-bit multiply through a per-backend hook (`llvm.smul.with.overflow` and `llvm.umul.with.overflow` in LLVM IR, or the high-word intrinsics `llvm.nvvm.mulhi.ll` and `llvm.nvvm.mulhi.ull` on NVIDIA; the Apple GPU backend (Mojo) names its own when it returns; Proposed, verify each).
- Division: `b == 0` raises `ZeroDivisionError`, signed `MIN // -1` raises `OverflowError`, floor correction `q -= 1` when the remainder is nonzero and signs differ, remainder takes the divisor's sign. Shifts: negative count raises `ValueError`; left shift checked with `a < (MIN >> b) or a > (MAX >> b)` for signed and `a > (MAX >> b)` for unsigned, count at least the width allowed only for zero; right shift by at least the width gives `-1 if a < 0 else 0`. Alignment-style `x + (m - x % m)` forms are checked on the final add only.
- Conversions: integer narrowing range check; float to integer `ValueError` for NaN and `OverflowError` for infinity or out of range; integer to float stays rounding.
- Integer `Reduce` SUM and PROD accumulate through the same checked helpers (`REDUCERS` in the NVVM printer; the emulator side is in `#num-divzero-oracle`), so an `i32` tile sum that overflows raises.
- Failure payload: the operation name and operands as `i64` scalars, class ids from `BUILTINS`. A failed check must survive fusion, reassociation and dead-code elimination. Compiler-generated address arithmetic is not checked, user-written arithmetic always is (owner decision, Q3).
- `tests/compiler/test_checked_arithmetic.py` (extends the file `#num-divzero-capture` creates) with run-time rows for the operators; `tests/kernels/number_ops.py`: `int_powers` (`u8` 255 cubed, `i32` overflow) and `split` (`x[i] + 1` at `u32` max) get in-range data plus one raising row each, and the matching expected values in `tests/frontend/test_numbers.py` `Case` tables change with them.

**Check.** `T krn/krn.py/tests/compiler/test_checked_arithmetic.py krn/krn.py/tests/frontend/test_numbers.py`: for u8, i8, i32 and u64 operand pairs the cuda-python backend raises exactly when `checked.*` raises and otherwise matches it bit for bit, after synchronization, with earlier writes visible; these rows run under `-m hardware`, and the llvmlite CPU backend joins them when it lands. Failure: `i8` 127 plus 1 on the cuda-python backend raises `OverflowError`.

Retired, 2026-11-13: superseded by the owner decision of 2026-11-09 (CONTRIBUTING rule 12): plain integer operators wrap, `checked_*` and `saturating_*` are the explicit forms; the checked lowering is built under #checked-arithmetic.

Retired, 2026-11-13: superseded by the owner decision of 2026-11-09 (CONTRIBUTING rule 12): plain integer operators wrap, so no `wrapping_*` family is built.

##### [~] Wrapping spelling {#num-divzero-wrapping}
Depends: #num-divzero-cases
Refs: 1, 32, 4

**Do.** Give modular arithmetic (hashes, generators, index mixing) an explicit spelling, since wrapping is no longer automatic (owner decision, Q2: a function family in `krn.math`, no flag, no wrapping integer type).

**Needs.**
- `compiler/capture.py`: the `GENERAL` set (line 118, the `krn.math` names resolved by dispatch), `call_package` (the `module == "krn.math" and name in GENERAL` branch), `Builder.general` and `general_pair`, `Builder.convert`.
- `dispatch/registry.py` `register`, `Expansion`, `Family`, `Instruction`, and `dispatch/overloads.py` (where `add_sat` is registered; `_saturating_add` already avoids overflow, so it stays valid under checking).
- `krn/math/__init__.py` (the typed `add_sat` overloads and `__all__` are the model for the new stubs), `compiler/ir.py` `Op`.

**Deliver.**
- `krn.math.wrapping_add`, `wrapping_sub`, `wrapping_mul`, `wrapping_neg`, `wrapping_shl` and `wrapping_cast(x, T.u8)` (low bits): stubs in `krn/math/__init__.py`, names added to `GENERAL`, one `register(name, Family.INT, Expansion(...))` each in `overloads.py`.
- IR: unchecked `Op` members `WADD`, `WSUB`, `WMUL`, `WSHL`, `WNEG` and a truncating cast node, lowered by the NVVM printer as the target's plain wrapping integer operation (no `nsw` or `nuw`); the emulator through `emulate.wrap`. `ir.py` is touched only here, in `#num-ir` and once in `#num-zero-dynamic`.
- Rows appended to `tests/compiler/test_checked_arithmetic.py` after `#num-divzero-cases`.

**Check.** `T krn/krn.py/tests/compiler/test_checked_arithmetic.py`: `wrapping_add(i8(127), i8(1)) == -128` on the CPU backend while `i8(127) + i8(1)` raises `OverflowError`; `wrapping_cast(u16(300), T.u8) == 44` while `T.u8(u16(300))` raises `OverflowError`.

Retired, 2026-11-13: superseded by the owner decision of 2026-11-09 (CONTRIBUTING rule 12): its first case (`i8(127) + 1` raises) is the opposite of the accepted behavior; the wrap and `checked_*` cases are shown by examples 206 and 232.

##### [~] Checked arithmetic cases {#num-divzero-cases}
Depends: #num-divzero-lowering
Refs: 1, 32, 4, 9

**Do.** One table of cases proves every rule of the contract on every backend.

**Needs.** `tests/compiler/test_checked_arithmetic.py` (created by `#num-divzero-capture`, extended by `#num-divzero-lowering`; this task adds the full table and the hardware rows), `tests/helpers/devices.py` (`CUDARun`), `tests/kernels/number_ops.py`.

**Deliver.** A module-level `CASES` list of named rows (the names are what `#num-docs` checks against the README): `i8(127) + 1` raises; `i16(127) + 1` is 128; `x // 0` raises `ZeroDivisionError`; `-7 // 3`, `-7 % 3`, `7 // -3`, `7 % -3` (`-3`, `2`, `-3`, `-2`); `i32 MIN // -1` raises `OverflowError`; `x << -1` raises `ValueError`; `i8(64) << 2` raises; `u8(1) << 8` raises; `i32(-5) >> 100 == -1`; `u8(200) >> 9 == 0`; the alignment form `x if x % m == 0 else x + (m - x % m)` for u32 `x = 4294967295`: `m = 5` returns `x` (the naive `x + m - 1` would overflow in the check itself), `m = 4` raises `OverflowError`; `abs(i32 MIN)` and `-i32 MIN` raise; float to integer of NaN and infinity; a u8 to u64 conversion never raises.

**Check.** `T krn/krn.py/tests/compiler/test_checked_arithmetic.py` passes on the CPU backend; the same file under `-m hardware` on CUDA. Failure: removing one check from the NVVM printer makes exactly the matching row fail.

#### [~] FMA boundary {#num-fma}
Depends: #num-ir #acc-family-contract
Refs: 1, 32, 4, 265, 268

**Do.** Distinguish fused multiply-add from separate product and sum boundaries; native matrix operations may use FMA or tensor instructions, but an explicit no-contraction or stored-product boundary must be preserved or refused. Equal accumulator dtypes do not establish equal bits.

**Needs.**
- Strict numerics already forbid contraction everywhere. On cuda-python the numeric-contract options go to libNVVM (`compile_options.STRICT_CUDA`: `ftz=False`, `fma=False`, `prec_div=True`), and the NVVM printer writes no LLVM `contract` or fast-math flag unless the numeric settings allow FMA. On the llvmlite CPU backend the IR carries no fast-math or contract flag. The Apple GPU backend (AIR through Metal, 2026-11-08) emits no contract or fast-math flag and sets denorms_disable and fast_math_disable, verified by exact two-rounding saxpy on the M4 Pro.
- `Fn.FMA` and `emulate.fused`; `ir.Accumulate` (the fusable-multiply-add hint was removed on 2026-11-09, since strict contraction made it unreachable); (the scalar fallback fuses each product, tested in `tests/compiler/test_fma_fallback.py`); `Contraction`, `ArithmeticSpec` and its `violated_by` from `#num-ir` and `#acc-family-contract`.

**Deliver.**
- `compiler/arithmetic_spec.py` `CONTRACTION` (the module `#acc-family-contract` creates): the effective contraction by route (separate multiply and add: `NONE`; explicit `math.fma` and `.fma()`: `FUSED` once; `Accumulate` scalar fallback: `FUSED` per product; matrix unit: `UNSPECIFIED`). `native_policy` (`#num-native`) prints it for each `Accumulate`, and `ArithmeticSpec.violated_by` uses it, so an explicit `ArithmeticSpec(family=MATRIX, contraction=NONE)` is refused by `#num-effective-arithmetic` with the route that fuses.
- `tests/compiler/test_fma_fallback.py` and `tests/backends/test_cuda_python.py`: assert that the default contract passes `ftz=False`, `fma=False` and `prec_div=True` to libNVVM and that the printed NVVM IR carries no `contract` flag; the stored-product boundary `p = a * b; s = p + c` equals the unfused result on every backend.
- "Equal accumulator dtypes do not establish equal bits": the existing `(1 + 2**-12) ** 2 - (1 + 2**-11)` case, kept as the named demonstration that a fused f32 accumulation (`acc += a @ b`) and a separately rounded f32 product then sum differ by `2**-24`.

**Check.** `T krn/krn.py/tests/compiler/test_fma_fallback.py krn/krn.py/tests/compiler/test_numerics.py krn/krn.py/tests/numerics/test_family.py`: `a * b + c` with a = 1 + 2**-23, b = 1 - 2**-23, c = -1 gives `0.0` (contraction would give -2**-46) on the CPU backend, and `math.fma` gives -2**-46. Failure: `ArithmeticSpec(family=MATRIX, contraction=NONE).violated_by(CONTRACTION["matrix unit"])` names `contraction`.

#### [~] Accuracy data {#num-accuracy}

**Do.** Record accuracy as structured data with a metric, a bound, a domain and an evidence status, distinguishing a guarantee, a vendor-tested limit and our measured sample. The group is done when its three children are.

**Needs.** `facts/fast_math.py` `ACCURACY` (15 operations by `nvidia`, `apple`, `amd`, plus the CPU text in `accuracy()`), `compiler/numerics.describe`, `tests/fast/test_counterparts.py`.

**Deliver.** The children's code and tests.

**Check.** `T krn/krn.py/tests/fast/test_counterparts.py krn/krn.py/tests/facts/test_accuracy_contracts.py`.

State, 2026-11-13: children built: contracts accepted, the oracle and the structured tests active.

##### [x] Audit missing contracts {#accuracy-contracts}
Refs: 1, 32, 4, 59

**Do.** Replace the strings of `ACCURACY` by structured `AccuracyContract` entries and complete the seven that have no finite bound: Apple exp10, log10, pow, tan, tanh and NVIDIA pow, tan. State composition, domain and special values; no finite universal bound is required where it is unjustified.

**Needs.** `facts/fast_math.py` (`ACCURACY`, `accuracy`, `relaxation`); the seven entries are the `UNBOUNDED` set in `tests/fast/test_counterparts.py`; sources 59 (NVIDIA error limits) and the Apple GPU numerics reference (the Apple GPU backend (Mojo) returns later).

**Deliver.**
- `AccuracyContract` frozen dataclass: `metric` (`EXACT`, `ULP`, `RELATIVE`, `ABSOLUTE`, `ALGORITHM`), `bound: float | None`, `domain`, `status` (`GUARANTEE`, `VENDOR_TESTED`, `MEASURED`), `composition: str | None`, `special_values`, `source`.
- All 45 entries migrated; the seven carry `bound=None`, a composition (for example `exp2(x * log2(10))`), the domain where the composition holds, and overflow, underflow, NaN and infinity behavior.
- `accuracy(name, target)` renders text from the contract and labels the status; `compiler/numerics.describe` output keeps its wording otherwise.

**Check.** `T krn/krn.py/tests/facts/test_accuracy_contracts.py` (new): every `(operation, vendor)` has a contract with a source and a domain; `bound is None` implies a non-empty composition; `accuracy("pow", Target.of("sm_90a"))` contains `composition`. Failure: a `MEASURED` entry rendered without the word `measured` fails.

##### [~] Measure independently {#accuracy-oracle}
Refs: 1, 32, 4, 60

**Do.** Provide a reference that measures ULP error against a high-precision or interval value with the correct input conversion, exponent range and subnormal treatment. MPFR precision alone does not reproduce an IEEE format.

**Needs.** `pyproject.toml` `dev` extra (add `python-flint`, whose arb balls give rigorous enclosures; it is already a workspace dependency; fall back to `mpmath` if a wheel is missing, Proposed); `tests/helpers/` conventions; `krn.fast.math` and `krn.math` functions.

**Deliver.** `tests/helpers/reference.py` (new): `exact(fn, x, bits)` (input converted exactly, evaluated at 200 or more bits), `round_to_format(value, exponent_bits, mantissa_bits)` (round to nearest even with the format's `emin`, `emax` and gradual underflow, overflow to infinity), `ulp_error(actual, exact, fmt)` (distance in units of the spacing around the correctly rounded value), and `measure(fn, inputs) -> Sample(max_ulp, worst_input, count)`. Raw hardware samples go to the lake with `mb data lake ingest`, never into git.

**Check.** `T krn/krn.py/tests/fast/test_reference.py` (new): `round_to_format` of `2**-149 * 0.75` for f32 is `2**-149` (subnormal rounding that plain MPFR precision gets wrong); `ulp_error(np.float32(1.0), exact=1 + 2**-24, f32)` is 0.5; numpy's f32 `exp` over a stratified sample of 64 mantissas per exponent has `max_ulp < 2` (a sanity bound for the harness, not a contract). Failure: `ulp_error` rejects a non-finite expectation with `ValueError`.

##### [~] Fix acceptance criteria {#accuracy-tests}
Depends: #accuracy-contracts #accuracy-oracle
Refs: 1, 32, 4, 9

**Do.** Replace the premise of the current expected failures, which search documentation for a finite-bound pattern, by structured contract validation and separate numerical cases; never promote a sampled maximum to a universal guarantee.

**Needs.** `tests/fast/test_counterparts.py` (`UNBOUNDED`, `BOUND`, `test_the_accuracy_table_lists_a_finite_bound` with `xfail(strict=True)`); `tests/helpers/reference.py`.

**Deliver.**
- Delete the regex test, `UNBOUNDED` and `BOUND`; add structural validation (status, source, domain, composition rule) and a test that no `MEASURED` entry is ever rendered as a guarantee.
- `tests/fast/test_accuracy_cases.py` (new): for each fast operation on the Apple GPU and CUDA hardware rows, the measured `max_ulp` over the domain sample is at most the contract bound when `bound` is set; a `bound=None` entry asserts only special values (NaN in, NaN out; documented overflow and underflow).

**Check.** `T krn/krn.py/tests/fast/test_counterparts.py krn/krn.py/tests/fast/test_accuracy_cases.py` pass with no `xfail`. Failure: lowering a contract bound below the measured value fails the matching hardware row.

State, 2026-11-13: `tests/integration/test_accuracy_figures.py` and `test_ulp_accuracy.py` validate the structured `Approximation` contracts and pass on both Mac devices (2026-11-13).

#### [x] Subnormal handling {#num-denormals}
Depends: #num-ir #num-config-snapshot #num-invariance-claims
Refs: 1, 32, 4

**Do.** Record input and output flushing per operation and target, refuse a portable request that a flushing target cannot preserve, and call out the limitation for native.

**Needs.** `facts/targets.py` `Target.denormal_flushes` (a set of operation names, `None` when unmeasured, today `_APPLE_FLUSHES` and empty sets for CPU and NVIDIA); `compiler/numerics.py` `strict_operations`, `check`, `_denormal_message`; `tests/compiler/test_denormals.py` (`measure`, which already separates subnormal operands from normal operands with a subnormal result); `Warn.warn_denormal_flush`.

**Deliver.**
- `denormal_flushes` becomes `Mapping[str, Flush] | None` with `Flush(Flag): INPUT, OUTPUT`; `_APPLE_FLUSHES` and the measured CPU and NVIDIA rows migrated, `test_denormals.measure` classifying lanes as input or output flushes.
- `compiler/numerics.check`: under `PORTABLE`, a strict float32 operation that the target flushes (or whose data is `None`) raises `TargetError` naming the operation, the target and `INPUT`/`OUTPUT`; under NATIVE and REPEATABLE it keeps the once-per-site `PrecisionWarning` callout. A software implementation that preserves subnormals may replace the refusal for one operation once it exists; none does today.

**Check.** `T krn/krn.py/tests/compiler/test_denormals.py`: with `reproducibility=PORTABLE`, an f32 add emitted for `apple_m4` raises `TargetError` mentioning `add` and the flush kind recorded for it; for `avx512` it emits; under NATIVE for `apple_m4` the existing warning still fires once. The Apple GPU measurement row joins with the Apple GPU backend (Mojo).

#### [~] Document the numerics {#num-docs}
Depends: #num-divzero-cases #num-zero-dynamic #acc-defaults-surface #num-product-boundary
Refs: 1, 32, 4, 197

**Do.** Write the user-facing text of what this feature changed, in the two files the repository rules require (`AGENTS.md`: update README.md and CHANGELOG.md when behavior changes).

**Needs.** `README.md` and `CHANGELOG.md` (newest entry on top); the case table of `tests/compiler/test_checked_arithmetic.py` (`CASES`); the behavior changes listed in the feature summary.

**Deliver.**
- A "Scalar semantics" section in `README.md`: checked integers with the exceptions, floor `//` and `%`, shifts, explicit wrapping (`krn.math.wrapping_*`), written evaluation order, strict numeric options and explicit FMA, an empty mean raising, and the reduction defaults `acc=f32` and `dtype=f32` with the f32 rounding cost (`2**24 + 1`).
- One `CHANGELOG.md` entry per changed behavior (checked arithmetic and floor division, empty mean, reduction defaults, product boundary of the scalar fold, cuBLASLt native f32 default, portable and repeatable settings).
- `tests/spec/test_readme_numerics.py` (new): every case name of `CASES` appears in the README section, so a case added or renamed without the text fails.

**Check.** `T krn/krn.py/tests/spec/test_readme_numerics.py`; `mb run --env krn krn-spec` still exports. Failure: deleting the `-7 // 3` line of the README section makes the test name the missing case.

### [~] Assign responsibility {#num-ownership}
Refs: 4, 2, 6

**Do.** Kernel design chooses a legal algorithm; compiler and runtime must preserve the requested contract. The group is done when its children are.

**Needs.** The contract chain `config-flat`, `num-ir`.

**Deliver.** The children's code and tests.

**Check.** `T krn/krn.py/tests/numerics/test_contract.py krn/krn.py/tests/numerics/test_dispatch.py`.

State, 2026-11-13: every live child is active (num-ir, num-dispatch, num-opaque).

#### [~] Compiler contract {#num-ir}
Depends: #config-flat
Refs: 4, 2, 6, 197, 204

**Do.** Represent accumulation dtype, contraction and reassociation permission, rounding and storage boundaries and required invariance in the IR and in inspection output, and reject contradictory options.

**Needs.**
- `compiler/ir.py` `Kernel` (has `space` and `cooperative` defaults to extend), `Reduce`, `Accumulate`, `Reduction`.
- `compiler/heuristics.py` `Decisions.numerics`.
- `Reproducibility` and `Invariance` from `#config-flat`.
- Accumulation dtype needs no new field: a reduction is a `Reduce` typed in the accumulator with an input `Cast` and a result `Cast` (`#acc-defaults-capture`).

**Deliver.**
- `compiler/contract.py`: `Contraction` (`NONE`, `FUSED`, `UNSPECIFIED`; as a permission only `NONE` exists, because the compiler never fuses a separate multiply and add; the other two describe effective behavior in `#num-fma`), `ReductionOrder` (`ROUTINE`, `PINNED`, `CANONICAL`), and frozen `NumericContract(reproducibility, invariance, contraction=NONE, reduction_order=ROUTINE)` with `validate()` raising `CaptureError` and `Contraction`/`ReductionOrder` text in `__str__` for the inspection row.
- `ir.Kernel.contract: NumericContract = NumericContract()` (this task and `#num-divzero-wrapping` are the only code edits to `ir.py`).
- Contradictions rejected (Proposed): `REPEATABLE` with `ROUTINE` order; `PORTABLE` without `CANONICAL` order; `BATCH`, `TILING` or `PARTITION` without `CANONICAL` order; any `contraction` other than `NONE`. `#num-config-snapshot` derives the order from the settings: NATIVE routine, REPEATABLE pinned, PORTABLE or any batch, tiling or partition request canonical.
- `Decisions.numerics` lists the contract and one line per boundary (accumulator, order, contraction).

**Check.** `T krn/krn.py/tests/numerics/test_contract.py` (new): `NumericContract(reproducibility=PORTABLE, reduction_order=ROUTINE).validate()` raises `CaptureError` naming both fields; the default contract validates; `capture(...)` of any kernel yields `kernel.contract == NumericContract()` and `Kernel.explain` shows it in the `numerics` row.

#### [~] Dispatch contract {#num-dispatch}
Depends: #num-ir #num-config-snapshot
Refs: 4, 2, 6

**Do.** Filter candidates by the requested contract before tuning, include algorithm and numerical policy in cache keys and benchmark records, and invalidate incompatible cached choices.

**Needs.** `lib/lib.py`: `Problem.precision` and `Candidate.precisions`, `Dispatcher._accepted` (builds `refused`, then the tuning `key` from fingerprint, arch, op, dtypes, bucket, `problem.precision`, `numerics_key`), `Dispatcher.choose` (`self.tuning.winners.get(choice.key)`), `LibOptions.determinism` / `Determinism` (`ANY`, `STABLE`), `cache/tuning.py` `TuningDb`. `Settings.key` is `repr(Settings)`, so the launcher caches (`CPUDevice.launcher`, `CUDADevice.launcher`) and `SourceLauncher.plan` already key on a new `Numerics` group.

**Deliver.**
- `Problem.contract: NumericContract`; `Determinism` replaced by `Reproducibility`; `Candidate.guarantees: ClassVar[frozenset[Reproducibility]]` (default `{NATIVE}`; `ours` declares `REPEATABLE`; cuBLASLt declares `REPEATABLE` with the reduction-scheme restriction) and `Candidate.invariances: ClassVar[Invariance]`.
- `_accepted` filters on them with a refusal reason per candidate; the key gains `contract.key`; the algorithm id a candidate reports is part of benchmark records; a stored winner that is no longer eligible is deleted from `TuningDb` and logged.
- `tests/numerics/test_dispatch.py` (new) and `tests/lib/test_lib.py`.

**Check.** `T krn/krn.py/tests/numerics/test_dispatch.py`: with a fake dispatcher of two candidates, one `NATIVE`-only, `reproducibility=REPEATABLE` selects only the other; `PORTABLE` with none raises `NoCandidate`/`TargetError` whose text lists each candidate's reason; the keys of NATIVE and REPEATABLE problems differ; a stored winner for the NATIVE key is not used under REPEATABLE.

Triage, 2026-11-12: built, its proof to redo. lib/lib.py: Candidate.guarantees and invariances ClassVars (lines 247 to 248), contract_refusal (278 to 283), NoCandidate (315), Declined (323), Compute.EXACT default (105, 212), the contract key in the tuning key (618), and a stored winner dropped with a log when ineligible (527 to 545). Reproduci…. Next proof: silo: a REPEATABLE request selects only a candidate that declares it; PORTABLE with none raises naming each reason.

#### [~] Opaque instructions {#num-opaque}
Refs: 4, 2, 6

**Do.** Record documented versus recovered behavior of tensor-core and vendor-library internals, and never infer portable equality from an instruction name.

**Needs.** `Target.mma` (`facts/targets.py`), `ir.Accumulate` lowering (the NVVM printer; the Apple SIMD-group matrix lowering returns with the Apple GPU backend (Mojo)), `lib/lib.py` `Compute` (`TF32`, `EMULATED`), the Hopper FP8 note on `Tile.mma` in `frontend/memory.py` (a 13-bit fused total, `promote_every`).

**Deliver.** `src/krn/facts/opacity.py` (new): `Provenance` (`DOCUMENTED`, `RECOVERED`, `UNKNOWN`), `OpaqueBehavior(name, documented, recovered, portable_equal=False, source)`, and `OPAQUE` with entries for the Hopper FP8 wgmma accumulation, `mma.sync` f16/bf16, Apple SIMD-group matrices, cuBLASLt `COMPUTE_32F_FAST_TF32`, `COMPUTE_32F_EMULATED_16BFX9` and FP8 `FAST_ACCUM`, plus `opaque_for(target, operation) -> OpaqueBehavior | None`. The portable refusal that quotes an entry is `#num-config-portable`'s.

**Check.** `T krn/krn.py/tests/facts/test_opacity.py` (new): every entry has a non-empty source and documented text; `portable_equal` is false for all; `opaque_for(Target.of("sm_90a"), "accumulate")` returns the `mma.sync` or wgmma entry and `opaque_for(Target.of("avx512"), "accumulate")` returns `None`. Failure: constructing an `OpaqueBehavior` with `portable_equal=True` and no `recovered` evidence raises `ValueError`.

#### [-] Oracle boundaries {#num-emulator}

**Do.** The emulator defines language semantics; a target execution model may replay a known tree and rounding sequence. Native bulk operations need contract-aware comparison, not equality to one universal tree. Use independent accuracy checks so emulator and backend agreement cannot hide a shared bug. The group is done when both children are.

**Needs.** `tests/helpers/devices.py`, `tests/helpers/reference.py` (`#accuracy-oracle`).

**Deliver.** The children's code and tests.

**Check.** `T krn/krn.py/tests/numerics/test_exact_cases.py krn/krn.py/tests/numerics/test_bulk_cases.py`.

##### [-] Bitwise cases {#num-emulator-exact}
Depends: #num-ir
Refs: 4, 2, 6

**Do.** Require exact bits for specified scalar and conversion semantics and for admitted reproducible operations, and spell out NaN payload and signed-zero treatment.

**Needs.** `tests/frontend/test_numbers.py` (`Case`, which already compares signed zero with `np.signbit`), `tests/compiler/test_numerics.py` `exact`, `emulator/emulate.py`.

**Deliver.**
- `tests/helpers/compare.py` (new): `Comparison` (`BITS`, `BITS_NAN_AS_CLASS`, `ULP(n)`, `RESIDUAL(tol)`), `compare(actual, expected, how)`. Rule: NaN payload and sign are unspecified and compare as one class; signed zero, infinities and subnormals compare exactly.
- `tests/numerics/test_exact_cases.py` (new): add, sub, mul, div, sqrt, fma, min, max, abs, neg, comparisons, f32 to f16 / bf16 conversion (round to nearest even) on a table of special values (`±0`, `±inf`, NaN, subnormals, the largest finite value), emulator against the llvmlite CPU backend once it lands, plus CUDA hardware rows where the target does not flush (the Apple GPU rows join with the Apple GPU backend (Mojo)). Admitted reproducible operations join the table as they land (`xfail(strict=True)` entries name the missing feature).

**Check.** `T krn/krn.py/tests/numerics/test_exact_cases.py`: `0.0 * -1.0` has the sign bit set on all backends; two NaNs with different payloads compare equal under `BITS_NAN_AS_CLASS`. Failure: `compare(-0.0, 0.0, BITS)` fails.

##### [-] Native bulk cases {#num-emulator-bulk}
Depends: #num-ir #num-emulator-exact
Refs: 4, 2, 6

**Do.** Check validity, special values and declared error or residual requirements of native bulk operations, recover or inspect the chosen schedule when possible, and avoid one loose global tolerance.

**Needs.** `tests/helpers/compare.py`, `lib.matmul`, tile reductions, `Decisions.numerics`.

**Deliver.** `tests/numerics/test_bulk_cases.py` (new): each bulk case names its comparison (sum: error bound `n * eps * sum(|x|)`; matmul: componentwise bound from the accumulate format; softmax: row sums equal 1 within bound) and asserts the schedule it ran (accumulate format and reduction order from the explanation) rather than a shared tolerance.

**Check.** `T krn/krn.py/tests/numerics/test_bulk_cases.py`: a 1000-term f32 sum on the CPU backend is within `n * eps * sum(|x|)` of the f64 reference; the same bound is violated by a deliberately truncated accumulate in a test double, proving the check can fail.

### [~] Configure reproducibility {#num-config}
Refs: 1, 2, 3, 4, 5

**Do.** Use flat keyword settings. Native is the decided default; repeatable and portable are explicit requirements with a declared scope. Unsupported requirements fail. Shape invariance is independent of reproducibility and accuracy.

```python
# Planned API — not available yet.
with krn.configure(
    reproducibility=krn.Reproducibility.REPEATABLE,
    invariance=krn.Invariance.TILING | krn.Invariance.PARTITION,
):
    result = operation(inputs)
```

**Needs.** `runtime/settings.py` `configure`, `Settings`, `current_settings`, `retained`.

**Deliver.** The children's code and tests.

**Check.** `T krn/krn.py/tests/runtime/test_settings.py krn/krn.py/tests/numerics/test_config.py`.

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; all 105 examples exit 0 on apple_m4 and neon). Examples: 215_numerics_request_reproducible_sums.py:92-97 (configure(reproducibility=REPEATABLE); three runs bit-equal), 110-132 (configure(invariance=TILING) refused TargetError; configure(reproducibility=PORTABLE, portable=...) refused; reproducibility PORTABLE without a set raises SettingError). Sweep: exit 0, 8 device lines. 452_threads_portable_sum_is_bitwise_across_widths.py:64-67 (configure(reproducibility=PORTABLE, portable=...)). Sweep: exit 0, 2 device lines. Not shown by an example: none. Caveat: neither example asserts that the scope restores NATIVE on exit.

#### [~] Flat settings {#config-flat}
Refs: 1, 2, 3, 4, 5, 92

**Do.** Add the numerical settings as flat keywords: `StrEnum` for one choice, `Flag` for independent requirements, booleans for independent switches, `IntFlag` only where an integer mask must be exchanged, unknown bits rejected. Keep accumulator dtype on the operation, and keep no global fast-math switch.

**Needs.**
- `runtime/settings.py`: `Precision.__post_init__` (coerces `Policy` the same way), `Settings`, `_change`, the `{"cache_dir": "cache.dir"}` alias in `configure`, `Value`, `Config` and `GroupView`, `Settings.validate(target)`.
- `tests/runtime/test_settings.py` `test_settings_metadata_is_complete`.
- Python's `enum` documentation (Ref 92): `Flag` boundary `STRICT`; there is no built-in `StrFlag`.

**Deliver.**
- `tests/numerics/__init__.py` (new, empty) beside `tests/numerics/test_config.py`.
- `src/krn/compiler/contract.py` (new; imports only `.dtypes`): `Reproducibility(StrEnum)` with `NATIVE`, `REPEATABLE`, `PORTABLE` and a `rank` for ordering; `Invariance(Flag, boundary=STRICT)` with `BATCH`, `LAYOUT`, `TILING`, `PARTITION`, `SOFTWARE`.
- `Numerics` frozen group in `settings.py` (`reproducibility`, `invariance`, each `metadata=SUPPORTED`), coercing strings and ints and raising `SettingError` naming `numerics.reproducibility` or `numerics.invariance`; `Settings.numerics`, the flat aliases `reproducibility` and `invariance` (a module-level `FLAT` mapping replaces the inline dict), `Config.numerics`, and `Numerics` in `Value` and `_change`.
- `krn.Reproducibility`, `krn.Invariance`, `krn.Numerics` exported from `src/krn/__init__.py` (the only edit to that file for this feature); `tests/test_public_surface.py` updated.
- No `acc` field and no fast-math field exist on any group.

**Check.** `T krn/krn.py/tests/numerics/test_config.py` (new) and `tests/runtime/test_settings.py`: `with krn.configure(reproducibility="repeatable", invariance=krn.Invariance.TILING | krn.Invariance.PARTITION): ...` gives `current_settings().numerics.reproducibility is Reproducibility.REPEATABLE` and restores NATIVE on exit. Failures: `krn.configure(reproducibility="fastest")` raises `SettingError`; `Invariance(1 << 9)` raises `ValueError`; `numerical_options(["--use_fast_math"])` still raises `TargetError`; no field name of any group contains `fast`.

#### [~] Freeze each launch {#num-config-snapshot}
Depends: #config-flat #num-ir
Refs: 1, 2, 3, 4, 5

**Do.** Use the existing scoped settings. Freeze the resolved contract before compilation and launch, include it in dispatch, autotuning and graph-cache identities, and make async tasks retain their snapshot.

**Needs.**
- `runtime/settings.py` `retained`, `snapshot_scope`, `Settings.key` (`repr`, so it already includes a new group), `ContextVar _scoped`.
- `compiler/capture.py` `capture()` (the `@retained` entry that builds the `Kernel`), `SourceLauncher.plan`, `CPUDevice.launcher`, `CPUGraph`, `CUDAGraph`.
- `tests/runtime/test_settings.py` `test_scopes_are_per_thread_and_async_task` and `test_concurrent_compiles_retain_starting_snapshot`.

**Deliver.**
- `NumericContract.of(numerics)` in `compiler/contract.py` (the `Numerics` group is imported under `TYPE_CHECKING` only, since `settings.py` imports `contract.py`), and `capture()` stores `NumericContract.of(current_settings().numerics)` in `Kernel.contract` (a single added line in `capture.py`).
- Tests that two snapshots differing only in `numerics.reproducibility` give different `Settings.key`, different launchers and different `plan` records; a graph recorded under REPEATABLE replays under that contract after the scope exits; an `asyncio` task created inside `with krn.configure(...)` keeps its contract after the scope ends.

**Check.** `T krn/krn.py/tests/numerics/test_snapshot.py` (new): `capture(...)` inside `krn.configure(reproducibility="repeatable")` has `kernel.contract.reproducibility is REPEATABLE`; outside it is NATIVE. Failure: a launcher pinned before the scope keeps `NATIVE` after the scope is entered, and the test asserts it (a contract frozen at capture is never re-read).

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; two readers). Examples: 216:39 (explained algorithm "ours" with guarantee REPEATABLE, asserted); 216:59 (vendor request under REPEATABLE refused by its guarantee, asserted); 216:67-68 (inner OperationRequirement(REPEATABLE) plans "ours" with REPEATABLE, the default plans NATIVE); 262:46-49 (NATIVE request inside a REPEATABLE scope refused, "native" and "repeatable" asserted); 262:57-58 (inner requirement realized REPEATABLE, default NATIVE). Not shown: Scope overrides defaults, an explicit requirement is not silently weakened, an incompatible one is rejected, and the realized algorithm and guarantee are reported, shown by two examples on both devices. Unshown: Realized.to_json and the envelope field (internal); the vendor algorithm is asserted only through its refusal on neon.

#### [~] Resolve requirements {#num-config-override}
Depends: #config-flat #num-ir #num-dispatch #num-repeatable #acc-family-contract
Refs: 1, 2, 3, 4, 5

**Do.** Scopes override defaults; an explicit operation requirement cannot be silently weakened. Reject incompatible requirements, and report the realized algorithm and guarantee. This task owns the explicit-request carrier and the realized record; `#num-effective-arithmetic` and `#num-config-envelope` fill them.

**Needs.**
- `NumericContract`, `Numerics`, `Envelope`, `ArithmeticSpec` (earlier tasks).
- `lib/lib.py`: `Problem` (frozen, hashed by the dispatcher caches), `matmul` (today only `precision: Compute` and `options: LibOptions` carry anything explicit), `Dispatcher.choose` and `_accepted`.
- The only explicit requests that exist today are on the library path. Kernel reductions get `acc=` and `dtype=` in `#acc-defaults-capture`, which records them as an `ArithmeticSpec` in the explanation rows; kernels have no reproducibility keyword, so for a kernel `resolve(scope, None)` is the scope itself.

**Deliver.**
- `src/krn/compiler/resolve.py` (new): `OperationRequirement` frozen dataclass (`reproducibility: Reproducibility | None = None`, `invariance: Invariance = Invariance(0)`, `arithmetic: ArithmeticSpec | None = None`), `Realized` frozen dataclass (operation, algorithm, guarantee, invariance, `envelope: Envelope | None`, `effective: ArithmeticSpec | None`, `to_json`), and `resolve(scope: NumericContract, operation: OperationRequirement | None) -> Realized`. Rule (Proposed): the effective reproducibility is the stronger of scope and operation; an operation weaker than its scope (explicit native inside a portable scope) is rejected with `SettingError` naming both; invariance flags union; any contradiction from `NumericContract.validate()` is rejected.
- `lib/lib.py`: `Problem.requirement: OperationRequirement | None = None`; `matmul(..., requirement=None)` passes it; `Dispatcher.realized(kind, problem) -> Realized` (internal) and the public experimental spelling `lib.explain_matmul(a, b, *, precision, epilogue, bias, requirement, options) -> Realized` (Proposed name, mirroring `Kernel.explain`), which plans without enqueuing.
- `tests/numerics/test_resolve.py` (new).

**Check.** `T krn/krn.py/tests/numerics/test_resolve.py`: scope REPEATABLE plus `OperationRequirement(reproducibility=PORTABLE)` gives PORTABLE; scope PORTABLE plus `OperationRequirement(reproducibility=NATIVE)` raises `SettingError` naming both; an inner `krn.configure` scope replaces the outer scope's value (scopes override defaults) but never an operation's explicit request; `lib.explain_matmul` on a CPU target returns a `Realized` whose `guarantee` is NATIVE and whose `algorithm` names the chosen candidate.

#### [~] Bound repeatability {#num-config-envelope}
Depends: #num-repeatable #num-dispatch #num-config-override #num-native-mapping
Refs: 1, 2, 3, 4, 5

**Do.** Same input bits, shape and declared device, software and algorithm envelope give the same bits: pin workspace, tunings, stream assumptions and seeds, and revalidate upgrades.

**Needs.** `Envelope` (`#num-repeatable`); the cuda-python backend's libNVVM, nvJitLink and driver versions (`cuda.bindings`); `lib.fingerprint`; `LibOptions.workspace_bytes`; `Dispatcher.tune` and `TuningDb`; cuBLAS reproducibility rules (Ref 2: same architecture, same stream and workspace configuration).

**Deliver.**
- In `compiler/envelope.py` (created by `#num-repeatable`): `Envelope.of(device, subject, settings)` collecting the live values (compile options, libNVVM / nvJitLink / cuda.bindings / driver / library versions, llvmlite for the CPU backend, workspace, stream count, lanes, tuning winner); `Envelope.verify(previous)` raising `TargetError` that lists the changed fields.
- In `lib/lib.py` `Dispatcher.choose`: under REPEATABLE the dispatcher never measures (`tune` behaves as `off`), uses a stored winner only if its envelope matches, and fills `Realized.envelope`; the multi-stream cuBLAS case without the documented `CUBLAS_WORKSPACE_CONFIG` setting raises `TargetError`.
- `Envelope.seed: int | None`, recorded `None` today because krn has no random primitive; tests assert that.

**Check.** `T krn/krn.py/tests/numerics/test_envelope.py` (new): two envelopes differing only in libNVVM version make `verify` raise with both version strings; identical envelopes pass; `Dispatcher.choose(..., operands=...)` with `tune="eager"` under REPEATABLE starts no measuring thread (`measuring == []`).

Triage, 2026-11-12: partly built. Missing: driver and toolchain versions in the dispatcher envelope; silo workspace-change proof.

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; all 105 examples exit 0 on apple_m4 and neon). Examples: 215_numerics_request_reproducible_sums.py:108-132 (Portable(targets, dtypes) refusals naming the target; SettingError without a set; sweep exit 0). 452_threads_portable_sum_is_bitwise_across_widths.py:62-77 (per device Portable, refusal naming reproducibility=portable; sweep exit 0). Not shown by an example: caveat: 452 iterates krn.devices(), so on the Mac only apple_m4 runs; the CPU admission path is never reached by any example.

#### [~] Bound portability {#num-config-portable}
Depends: #num-portable #num-config-override #num-config-snapshot #num-denormals #num-opaque
Refs: 1, 2, 3, 4, 5

**Do.** Name operations, dtypes, targets and invariances of a portable request. A fixed tree is insufficient when FMA, subnormals, math approximations or hardware accumulation differ. Unsupported requests raise `TargetError`.

**Needs.** `facts/portability.py` (`#num-portable`), `facts/opacity.py`, `Target.denormal_flushes`, `Settings.validate`.

**Deliver.**
- `Portable` frozen dataclass in `facts/portability.py` (`targets`, `dtypes`, optional `operations`), a `portable` field on `Numerics` and the flat alias `portable` in `settings.py`, and `krn.Portable` exported from `src/krn/__init__.py` (one line; this task is the second and last editor of that file, after `#config-flat`) with `tests/test_public_surface.py` updated.
- `Settings.validate(target)`: under PORTABLE the current target must be in the named set; `compiler/numerics.check_portable(kernel, target)` checks each operation and dtype against `PORTABLE` for every named target and raises `TargetError` naming the first operation, dtype and target that fail and why (flush, approximation, opaque accumulation, order).

```python
krn.configure(
    reproducibility=krn.Reproducibility.PORTABLE,
    portable=krn.Portable(targets=("avx512", "sm_90a"), dtypes=(T.f32,)),
)
```

**Check.** `T krn/krn.py/tests/numerics/test_portable.py` (new): an f32 add kernel emits under the set above; naming `apple_m4` raises `TargetError` mentioning `add` flushing; `math.exp` raises mentioning "no shared algorithm"; a kernel with `acc += a @ b` for `sm_90a` raises `TargetError` quoting the `facts/opacity.py` entry; PORTABLE without a `portable` set raises `SettingError`.

#### [~] Test useful promises {#num-config-cases}
Refs: 1, 2, 3, 5

**Do.** Test each operation family by perturbing one factor at a time against the table of promises. The group is done when its five cases are.

**Needs.** The table and runner of `#num-case-table`.

**Deliver.** The children's code and tests.

**Check.** `T krn/krn.py/tests/numerics/` passes.

State, 2026-11-13: five of six cases are active; #num-case-matmul waits for a card.

##### [~] Promise table {#num-case-table}
Depends: #config-flat
Refs: 1, 2, 3, 5

**Do.** Give the five case files one table type and one runner, so a promise is a row and a perturbation is one changed factor.

**Needs.** `Reproducibility` and `Invariance` from `#config-flat`; the `xfail(strict=True)` convention of `tests/fast/test_counterparts.py`.

**Deliver.** `tests/numerics/promises.py` (new): frozen `Promise(operation, perturbation, level, expected, needs=None)` with `expected` one of `EQUAL`, `MAY_DIFFER`, `REFUSED`, and `run(promises, executor)`, which turns a row whose `needs` names a missing feature (a roadmap id) into `pytest.param(..., marks=xfail(strict=True, reason=needs))`, so the row flips when the feature lands. The helper owns no cases.

**Check.** `T krn/krn.py/tests/numerics/test_promises.py` (new): a row `EQUAL` with two equal arrays passes, `MAY_DIFFER` accepts either, `REFUSED` passes only when the executor raises `TargetError`. Failure: an `EQUAL` row with arrays that differ in one bit fails the runner.

##### [~] Elementwise add {#num-case-add}
Depends: #num-case-table #num-fma #num-config-portable
Refs: 1, 2, 3, 4, 5

**Do.** Portable where rounding, subnormals and special values agree; fused expressions need a contraction rule.

**Needs.** `facts/portability.py`, `Target.denormal_flushes`, `tests/compiler/test_numerics.py` strict programs.

**Deliver.** `tests/numerics/test_case_add.py` (new): f32 add over a table of special values on the CPU backend (avx512), and CUDA hardware rows; `a * b + c` unfused versus `math.fma` fused.

**Check.** `T krn/krn.py/tests/numerics/test_case_add.py`: under PORTABLE with targets `("avx512", "sm_90a")` the subnormal and `-0.0` cases are bit equal across the CPU backend and the CUDA hardware row; with `apple_m4` in the set the request raises `TargetError`.

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; all 105 examples exit 0 on apple_m4 and neon). Examples: 215_numerics_request_reproducible_sums.py:92-97 (cancellation row `[1e8, 14 ones, -1e8]` under REPEATABLE: three runs asserted bit-equal at line 97) and 111-112 with 68-69 (`invariance=TILING` refused with the fragment `keeps no invariance`, output asserted untouched; apple_m4, exit 0); 452_threads_portable_sum_is_bitwise_across_widths.py:61-82 (the portable canonical sum: neon gives "bitwise equal at threads (32, 64, 128)" equal to the canonical tree, and apple_m4 refuses it by name; exit 0 on both); 210_numerics_sum_rows_with_explicit_accumulators.py:84-119 (explicit accumulators, the 2**24 + 1 rounding asserted at lines 100-106; apple_m4, exit 0).

##### [~] Reduction {#num-case-sum}
Depends: #num-case-table #num-padding-case #num-shape-case #acc-defaults
Refs: 1, 2, 3, 4, 5

**Do.** Repeatability may pin a tree; tile and partition invariance need a canonical logical tree or a reproducible accumulator; padding is not always neutral for NaNs or signed zero.

**Needs.** the NVVM printer's `reduce` (sequential per output element), `emulate.REDUCE` (numpy pairwise), `emulator/reduction.py` `lane_reduce` (documented lane tree, imported nowhere today), `Decisions.lanes`.

**Deliver.** `tests/numerics/test_case_sum.py` (new): random f32 rows give different bits between the cuda-python backend (hardware row) and the emulator (allowed, native); the same backend is run-to-run equal and equal across `run.workers` 1 and 4 (repeatable); a user loop summing tiles of 16 versus 64 differs on cancellation data (documented tiling variance); `TILING | PARTITION` requests raise `TargetError` until `#reduce-canonical` (`xfail(strict=True)` entries name it); padding rows reuse `#num-padding-case`.

**Check.** `T krn/krn.py/tests/numerics/test_case_sum.py`: integer-valued rows are bit equal across backends; the cancellation row `[1e8, 1, -1e8]` in f32 sums to 0.0 sequentially (the lowered kernel, `np.sum`) and to 1.0 through `lane_reduce`'s butterfly (verify when writing), which is the recorded order dependence. Failure: `invariance=TILING` on the kernel raises `TargetError`.

##### [!] Tensor-core GEMM {#num-case-matmul}
Depends: #num-case-table #num-native-mapping #num-config-envelope #num-opaque
Refs: 1, 2, 3, 4, 5

**Do.** Native and fixed-envelope repeatability are useful; portable bits may require a slower composed algorithm; opaque hardware steps are not a cross-generation guarantee.

**Needs.** `lib.matmul`, `LibOptions`, candidates `ours`, `host`, `cublaslt`, `Compute`, `facts/opacity.py`.

**Deliver.** `tests/numerics/test_case_matmul.py` (new): native run-to-run equality on one machine; REPEATABLE through `ours` (CPU) and cuBLASLt with the reduction scheme restricted (CUDA hardware row), with the explanation naming the algorithm; `invariance=BATCH` for m = 1 versus m = 64 rows is satisfied only by a candidate that declares it, else `NoCandidate`; PORTABLE raises `TargetError` quoting the opaque entry.

**Check.** `T krn/krn.py/tests/numerics/test_case_matmul.py`: on CPU, `matmul(a, b)` twice gives equal bits and REPEATABLE selects `ours`; PORTABLE raises `TargetError`. CUDA hardware row on the RTX 5080 host.

##### [~] Atomic scatter {#num-case-scatter}
Depends: #num-case-table #num-repeatable
Refs: 1, 2, 3, 4, 5

**Do.** A seed does not fix floating addition order; use ordered segmentation or reproducible accumulation; racing non-atomic writes remain invalid.

**Needs.** `frontend/atomic.py` (`AtomicOp.ADD`, `plan`, `reference`), `check_repeatable`, `#reduce-accumulator` for the future reproducible path.

**Deliver.** `tests/numerics/test_case_scatter.py` (new): scatter-adding f32 values with `atomic.add` in two input permutations (same multiset) gives different bits at `run.workers=1`; REPEATABLE refuses the kernel; a numpy reference summing each segment in canonical (index, value bits) order is permutation invariant; the krn segmented path is an `xfail(strict=True)` naming `#reduce-accumulator`.

**Check.** `T krn/krn.py/tests/numerics/test_case_scatter.py`: the two permutations of `[1e8, 1.0, -1e8, 1.0]` into one cell differ; the canonical reference does not.

##### [~] Math and solvers {#num-case-solver}
Depends: #num-case-table #accuracy-oracle #num-config-portable #num-emulator-exact #num-emulator-bulk
Refs: 1, 2, 3, 4, 5

**Do.** Matching vendor accuracy does not imply equal bits; portable transcendental functions need a shared algorithm; repeated eigenvalues require residual or subspace comparisons, not equal eigenvectors.

**Needs.** `krn.math` (`exp`, `log`, `sin`), `tests/helpers/reference.py`, `tests/helpers/compare.py` (`RESIDUAL`), `lib.Op.CHOLESKY`.

**Deliver.** `tests/numerics/test_case_solver.py` (new): `exp`, `log`, `sin` on the emulator (numpy) and the cuda-python backend (libdevice, hardware row) are each within their contract ULP bound but not bit equal over a sample; PORTABLE raises `TargetError` ("no shared algorithm"); `compare(..., RESIDUAL)` helpers `subspace_angle` and `eig_residual` validated on `numpy.linalg.eigh` of a matrix with a repeated eigenvalue under two eigenvector bases (residuals and principal angles pass while vectors differ); Cholesky of an SPD matrix compared exactly because the factor is unique.

**Check.** `T krn/krn.py/tests/numerics/test_case_solver.py`: the repeated-eigenvalue pair passes `RESIDUAL` and fails `BITS`. Failure: a basis that is not an eigenbasis fails `RESIDUAL`.

### [x] Defaults and result type {#acc-defaults .contract}
Depends: #acc-f32-decision #acc-result-decision #num-ir
Refs: 197, 233, 265, 268

**Superseded (owner, 2026-11-09):** a reduction returns its operand's dtype ("`Tile[f16].sum()` is `Tile[f16]`, accumulated in f32"). The default accumulator is f32 for floats of 32 bits or fewer, f64 for f64, and the operand type for integers; `Acc=` changes only the accumulator and `D=` only the result, and both conversions are checked. The f32 and f32 defaults below are historical; lane MG21 implements the new rule.

**Do.** Implement independent defaults acc=f32 and dtype=f32 for arithmetic reductions exposing these keywords; an explicitly supplied dtype does not change acc and an explicitly supplied acc does not change dtype.

- Apply this to sum, mean, prod, norm and logsumexp where admitted; argmax indices, any/all booleans and host metadata retain their own types.
- Convert admitted real inputs to the requested accumulator and convert the completed result once to dtype; complex input requires explicit compatible complex types, never silent imaginary-part loss.
- Ordinary rounding such as integer 2\*\*24+1 becoming 16777216 in f32 is not overflow; document this cost of the simple defaults and retain explicit wider control.
- Reject unavailable types, including unsupported native f64 paths, with a target-specific error; do not silently emulate or narrow.

```python
# Accepted design; implementation is still pending.
x.sum()                         # acc=f32, dtype=f32
x.sum(acc=T.f64)                 # acc=f64, dtype=f32
x.sum(dtype=T.f64)               # acc=f32, dtype=f64
x.sum(acc=T.f64, dtype=T.f64)     # acc=f64, dtype=f64
# For f32 [2**24, 1]: 16777216, 16777216, 16777216, 16777217.
```

**Needs.** The two children. Owner decision (Q1) on what "admitted" means: the defaults apply to float operands of at most 32 bits (f16, bf16, f32, and narrow floats after `.to`). An f64 or 64-bit integer operand with the default accumulator raises a `CaptureError` asking for an explicit `acc=`. Integer tiles keep their integer type with checked overflow for `sum` and `prod` unless `acc=` or `dtype=` is given; `mean`, `norm` and `logsumexp` of integers need an explicit float conversion, as `mean` already does. The scalar generator fold `sum(..., acc=)` keeps the terms' type and honors an explicit `acc=` only. Out of scope and left alone: `data/columns.py` `reduce` (Arrow null semantics, its own `acc` defaults), `max` and `min` (no accumulator), `softmax` and `log_softmax`.

**Deliver.** `acc-defaults-capture` and `acc-defaults-surface`; the README and changelog entry that states the f32 rounding cost is `#num-docs`.

**Check.** `T krn/krn.py/tests/compiler/test_reduction_defaults.py krn/krn.py/tests/frontend/test_ops.py`.

#### [~] Capture and lower acc and dtype {#acc-defaults-capture}
Refs: 197, 233, 265, 268

**Do.** Capture `acc=` and `dtype=` on sum, mean, prod, norm and logsumexp: convert the operand to the accumulator, reduce in it, and convert the result once to `dtype`.

**Needs.**
- `compiler/capture.py` `Builder.reduction` (parses only `axis` and `keepdims` today; the `norm` and `logsumexp` cases compose `Math` and `Reduce` over the element dtype), `Builder.reduce` (types the result with `base.dtype`), `Builder.dtype_arg` (accepts types and selectors such as `T.acc(...)`, `T.fp.min`), `Builder.convert`, `float64_refusal`.
- `ir.Reduce`, `ir.Cast`; the NVVM printer's `reduce`; `emulate.REDUCE`.

**Deliver.**
- The IR shape `Cast(dtype, Reduce(op, Cast(acc, x)))`; for `norm` and `logsumexp` the operand is converted to `acc` before the internal squares or exponentials, so f16 input does not overflow in a square; `acc` equal to the element dtype and `dtype` equal to `acc` add no `Cast`.
- Defaults f32 and f32 for float operands of at most 32 bits. An f64 operand, or a 64-bit integer operand, with the default accumulator is refused with a `CaptureError` that asks for an explicit `acc=` (owner decision, Q1). On a target without f64 an explicit f64 raises `TargetError` through `float64_refusal`. Complex input needs explicit complex types.
- Integer tiles (owner decision, Q1): `sum` and `prod` keep the element type, so no f32 conversion enters the IR and overflow is the checked arithmetic of `#num-divzero-lowering`; an omitted `acc` is the element type and an omitted `dtype` follows `acc` (Proposed), so `sum(acc=T.i64)` widens and returns i64; `mean`, `norm` and `logsumexp` of an integer tile keep today's refusal ("needs a float tile").
- The scalar generator `sum(..., acc=)` (`Builder.fold`) is untouched here.
- `tests/compiler/test_reduction_defaults.py` (new).

**Check.** `T krn/krn.py/tests/compiler/test_reduction_defaults.py`: a (1, 2) tile `[2**24, 1]` in f32 gives `16777216`, `16777216`, `16777216`, `16777217` for the four keyword forms in the example, on the CPU backend, with the result dtype f32, f32, f64, f64. f16 input `[300, 300]` `norm()` does not overflow. An i32 tile `[1, 2]` `.sum()` is 3 of dtype i32 with no f32 `Cast` in the IR, `.sum(acc=T.i64)` returns i64. Failures: `x.sum(acc=T.f64)` for target `apple_m4` raises `TargetError` mentioning f64; `x.sum()` on an f64 tile raises `CaptureError` asking for `acc=`; `.mean()` of the i32 tile raises `CaptureError` matching `needs a float tile`.

#### [~] Typed fluent surface {#acc-defaults-surface}
Depends: #acc-defaults-capture #num-zero
Refs: 197, 233

**Do.** Expose the keywords in the fluent API with result types that follow `dtype` and the element type. This task owns the reduction declarations of `src/krn/frontend/tile.py` and `src/krn/frontend/tensor.py`; the other tasks that change their docstrings (`#num-zero` before it, `#num-zero-dynamic` and `#num-softmax-nonfinite` after it) edit only the docstrings.

**Needs.** `frontend/tile.py` and `frontend/tensor.py` (the reduction declarations, written by hand), `tests/frontend/test_ops.py`, `tests/spec/test_docstrings.py`, `ty` and `pyrefly` through `mb run --env krn krn-ty` and `mb run --env krn krn-pyrefly`.

**Deliver.**
- The arithmetic reductions (`sum`, `mean`, `prod`, `norm`, `logsumexp`) declared with `acc` and `dtype` keywords and overloads selected by the annotation of `self` (Proposed): on a float tile, no `dtype` gives `Tile[f32, ...]`; on an integer tile, `sum` and `prod` with no `dtype` give the element type (or `acc` when given) and `mean`, `norm`, `logsumexp` exist only on the float overload; `dtype: type[D]` gives `Tile[D, ...]` and a selector gives `Tile[FloatingPoint, ...]` on both; `max` and `min` unchanged.
- Docstrings state the two defaults and the f32 rounding cost.

**Check.** `T krn/krn.py/tests/frontend/test_ops.py` and the `krn-ty` and `krn-pyrefly` tasks: `x.sum(dtype=T.f64)` on an f32 tile type-checks as an f64 tile and `.sum()` on an i32 tile as an i32 tile. Failures: a line of `tests/typing/*_bad.py` calling `mean` on an integer tile is reported by both checkers, since no integer overload of `mean`, `norm` or `logsumexp` exists.

### [x] Native matrix arithmetic {#acc-f32-decision .decision}
Refs: 1, 152, 265, 268

Default matrix arithmetic follows the selected native routine's documented policy. Keep a separate explicit precision requirement; do not force pedantic FP32 globally and do not equate native with TF32. Name the cuBLAS/cuBLASLt routine, compute type and effective environment controls in its receipt. Accepted direction; changing the current f32 pedantic adapter and qualifying effective defaults remain implementation tasks.

### [x] Result dtype {#acc-result-decision .contract}
Refs: 197, 233, 265, 268

Historical agreement recorded here used dtype to select its default accumulator; that agreement is superseded by the owner’s independent acc=f32 and dtype=f32 defaults, so dtype-only now changes only the result type. Those defaults are in turn superseded by the operand-type result of #acc-defaults (owner, 2026-11-09): `x.sum()` on f16 is f16, accumulated in f32.

```python
# Accepted design; implementation is still pending.
x.sum()                         # acc=f32, dtype=f32
x.sum(acc=T.f64)                 # acc=f64, dtype=f32
x.sum(dtype=T.f64)               # acc=f32, dtype=f64
x.sum(acc=T.f64, dtype=T.f64)     # acc=f64, dtype=f64
# For f32 [2**24, 1]: 16777216, 16777216, 16777216, 16777217.
```

### [x] Accumulator-only result {#acc-only-result-decision .contract}
Refs: 197, 313, 273

Superseded in its defaults by #acc-defaults (owner, 2026-11-09): the result defaults to the operand's dtype. The independence holds. Historical text: acc-only changes accumulation and keeps the default f32 result; dtype-only changes the result and keeps default f32 accumulation, with both keywords needed for a fully f64 reduction.

```python
# Accepted design; implementation is still pending.
x.sum()                         # acc=f32, dtype=f32
x.sum(acc=T.f64)                 # acc=f64, dtype=f32
x.sum(dtype=T.f64)               # acc=f32, dtype=f64
x.sum(acc=T.f64, dtype=T.f64)     # acc=f64, dtype=f64
# For f32 [2**24, 1]: 16777216, 16777216, 16777216, 16777217.
```

### [~] Arithmetic families {#acc-family-contract .contract}
Depends: #acc-f32-decision #acc-result-decision #num-ir
Refs: 1, 173, 197, 204, 265, 268

**Do.** Record storage dtype, product-input conversion, multiply/accumulate format, contraction, reduction ordering and intermediate storage, scaling/epilogue precision and output conversion separately for pointwise, reduction, dot and matrix operations. Accept vendor defaults only for unspecified requirements; reject combinations whose effective backend behavior violates explicit requirements.

**Needs.** `compiler/contract.py` (`Contraction`, `ReductionOrder` from `#num-ir`, read only); `lib/lib.py` `Compute`, `Problem` (read only); `frontend/numerics.py` `Accumulator`, `acc`, `widens_to`.

**Deliver.**
- `compiler/arithmetic_spec.py` (new): `Family` (`POINTWISE`, `REDUCTION`, `DOT`, `MATRIX`) and one frozen `ArithmeticSpec` used for both a request and an effective record: `family`, `storage`, `product_input`, `accumulate`, `contraction`, `reduction_order`, `partial_storage`, `fast_accumulation`, `scaling`, `output`, each `None` when unspecified (request) or unknown (effective).
- Formats are a closed `Format(StrEnum)` in the same module (`F64`, `F32`, `TF32`, `BF16`, `F16`, `F8E4M3FN`, `F8E5M2`, and the other names of `frontend.numerics.name_of`; Proposed), because `compiler.dtypes.Dtype` has no TF32.
- `ArithmeticSpec.violated_by(effective) -> tuple[str, ...]`: lists each explicit field that differs from a known effective value, and each explicit field whose effective value is unknown (an unverifiable explicit request is refused, never assumed satisfied).
- A table of what each family records today, in the module docstring.

**Check.** `T krn/krn.py/tests/numerics/test_family.py` (new): `ArithmeticSpec(family=MATRIX, accumulate=f32, partial_storage=f32).violated_by(ArithmeticSpec(family=MATRIX, accumulate=f32, partial_storage=f16))` names `partial_storage`; an unspecified request accepts any effective record; an explicit `accumulate` against an effective `None` is reported as unverifiable.

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; two readers). Examples: 227:121-123 (scale kernel under block tiles (8, 16) and (4, 32), launched with Tiles(x.shape, ...), bit-equal at 123); 227:113-115 (row max tiled 16 and 32 wide, bit-equal at 115); 227:139-142 (row_sum under invariance BATCH and TILING refused with "keeps no invariance", asserted at 83 and 143 that the output is untouched); 215:110-114 with the context manager at 62-72 (row_sum under TILING refused with TargetError fragment "keeps no invariance", output asserted zero at line 69). Not shown: ACCEPT. Both Do behaviors are asserted by two examples on the Mac: tilings are compared for the elementwise kernel and row max, and the row sum with a TILING request is refused. Notes only: the row max is compared at 16 and 32 lanes (227:113-115), not at the (8, 16) and (4, 32) shapes the Deliver names; the INVARIANT-table gate that the Deliver describes is internal and not shown; 176:45-46 is a launch-tiling copy check, not an invariance comparison.

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; two readers). Examples: 227:121-123 (scale kernel under block tiles (8, 16) and (4, 32), launched with Tiles(x.shape, ...), bit-equal at 123); 227:113-115 (row max tiled 16 and 32 wide, bit-equal at 115); 227:139-142 (row_sum under invariance BATCH and TILING refused with "keeps no invariance", asserted at 83 and 143 that the output is untouched); 215:110-114 with the context manager at 62-72 (row_sum under TILING refused with TargetError fragment "keeps no invariance", output asserted zero at line 69). Not shown: ACCEPT. Both Do behaviors are asserted by two examples on the Mac: tilings are compared for the elementwise kernel and row max, and the row sum with a TILING request is refused. Notes only: the row max is compared at 16 and 32 lanes (227:113-115), not at the (8, 16) and (4, 32) shapes the Deliver names; the INVARIANT-table gate that the Deliver describes is internal and not shown; 176:45-46 is a launch-tiling copy check, not an invariance comparison.

### [x] Tiling invariance {#num-tiling-case .verify}
Depends: #num-config-portable #num-invariance-claims
Refs: 7, 8

**Do.** Compare the same logical operation under different launch tilings only when the requested reproducibility subset promises that invariance.

**Needs.** `Invariance.TILING`, `INVARIANT` and `check_invariance` (`#num-invariance-claims`), `Tiles` and `Blocks(threads=...)` launches, `tests/kernels/ragged.py`.

**Deliver.** `tests/numerics/test_tiling_case.py` (new): an elementwise kernel and `row_max` under tile shapes (8, 16) and (4, 32) are bit equal and therefore tested; `row_sum` is not compared (no `TILING` promise) and its request raises `TargetError`; the comparison runs only for operations whose `INVARIANT` entry contains `TILING`.

**Check.** `T krn/krn.py/tests/numerics/test_tiling_case.py`: elementwise and max are bit equal across tile shapes on the CPU backend; `invariance=TILING` on `row_sum` raises `TargetError`.

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; two readers). Examples: 227:121-123 (scale kernel under block tiles (8, 16) and (4, 32), launched with Tiles(x.shape, ...), bit-equal at 123); 227:113-115 (row max tiled 16 and 32 wide, bit-equal at 115); 227:139-142 (row_sum under invariance BATCH and TILING refused with "keeps no invariance", asserted at 83 and 143 that the output is untouched); 215:110-114 with the context manager at 62-72 (row_sum under TILING refused with TargetError fragment "keeps no invariance", output asserted zero at line 69). Not shown: ACCEPT. Both Do behaviors are asserted by two examples on the Mac: tilings are compared for the elementwise kernel and row max, and the row sum with a TILING request is refused. Notes only: the row max is compared at 16 and 32 lanes (227:113-115), not at the (8, 16) and (4, 32) shapes the Deliver names; the INVARIANT-table gate that the Deliver describes is internal and not shown; 176:45-46 is a launch-tiling copy check, not an invariance comparison.

### [~] Layout promise {#num-layout-scope .contract}
Depends: #num-invariance-claims #num-divzero-capture #num-zero
Refs: 7, 8

**Do.** Define which layout changes preserve the requested numerical guarantee and require an explicit unsupported-view error before positive-strided execution is admitted.

**Needs.** `runtime/runtime.py` `CPUTensor` (raises a plain `ValueError` for a non-contiguous array today; this task follows `#num-zero`, the other editor of that file), the cuda-python runtime's `CUDATensor`; `compiler/errors.py` and `src/krn/errors.py` (this task follows `#num-divzero-capture`, the other editor); `Invariance.LAYOUT`; the layout feature `#layout-contract` owns strides.

**Deliver.**
- `compiler/errors.py` `UnsupportedViewError(ValueError)` with the array's strides, the reason and the remedy (`np.ascontiguousarray`, an explicit copy), exported from `krn.errors`, raised by the tensor constructors and by `to_device`.
- A "Layout promise" docstring in `compiler/invariance.py` (created by `#num-invariance-claims`): an elementwise operation and a reduction ordered by logical index (canonical) are layout invariant; a routine-ordered reduction is not promised; a transposed or strided view needs `#layout-contract` before it executes.

**Check.** `T krn/krn.py/tests/numerics/test_layout.py` (new): `CPUTensor(np.asfortranarray(np.ones((3, 4), np.float32)))` raises `UnsupportedViewError` whose message contains `strides` and `np.ascontiguousarray`; a contiguous array is accepted; `UnsupportedViewError` is a `ValueError`.

### [~] Native routine map {#num-native-mapping}
Depends: #acc-f32-decision #num-dispatch #num-config-override
Refs: 266, 265

**Do.** Define an omitted-control mapping per routine and dtype, replacing the current f32 cuBLASLt pedantic default with ordinary `COMPUTE_32F` while preserving explicit stricter requests and recording that Lt requires an explicit compute type.

**Needs.** `lib/lib_cublaslt.py` `_FORMATS` (`(f32, f32, f32)` is `COMPUTE_32F_PEDANTIC`), `_COMPUTES`, `Plan.__init__` (`matmul_desc_create(compute, scale)`), `lib/lib.py` `Compute` (`STRICT`, `TF32`, `EMULATED`); the other matmul adapters `lib_ours.py`, `lib_host.py`, `lib_blas.py`, `lib_accelerate.py`, `lib_mps.py`; Refs 265 and 266.

**Deliver.**
- `Compute.EXACT` as the omitted-control default of `lib.matmul` and `Problem`; `STRICT` stays the explicit stricter request.
- `ROUTINE_MAP` per adapter, dtype triple and `Compute`: cuBLASLt `NATIVE` f32 maps to `COMPUTE_32F`, `STRICT` f32 to `COMPUTE_32F_PEDANTIC`, f16/bf16 to `COMPUTE_32F`, f64 to `COMPUTE_64F`; the other adapters record their documented omitted-control behavior. The module docstring states that `cublasLtMatmulDescCreate` requires an explicit compute type, so the map is mandatory.
- `lib.matmul` docstring and the PrecisionWarning text updated (no warning for native).

**Check.** `T krn/krn.py/tests/lib/test_lib.py`: the pure mapping function returns `COMPUTE_32F` for `(Compute.EXACT, (f32, f32, f32))` and `COMPUTE_32F_PEDANTIC` for `STRICT`; ordinary native execution emits no `PrecisionWarning`. Failure: a dtype triple outside the table raises `Declined` with the documented triples. CUDA row on the RTX 5080 host runs a 64 by 64 f32 matmul on both.

Triage, 2026-11-12: partly built. Missing: a per-adapter map or recorded omitted-control behaviour for each adapter present; silo 64x64 f32 run under EXACT and STRICT.

### [~] Effective arithmetic {#num-effective-arithmetic}
Depends: #num-native-mapping #acc-family-contract #num-config-envelope
Refs: 272, 265

**Do.** Expose requested and effective storage, product conversion, compute, partial storage, result, algorithm, workspace and relevant environment overrides, reporting opaque details as unknown and rejecting conflicts with explicit requirements.

**Needs.**
- `ArithmeticSpec.violated_by` (`#acc-family-contract`), `ROUTINE_MAP` (`#num-native-mapping`), `Realized.effective` and `Problem.requirement` (`#num-config-override`), `lib/lib.py` `Candidate`, `LibOptions.workspace_bytes`.
- The environment controls the cuBLAS 13 documentation names (read from Refs 265 and 272): `NVIDIA_TF32_OVERRIDE` (`0` turns TF32 off for every NVIDIA library; section `cublasComputeType_t`), `CUBLAS_EMULATION_STRATEGY` (`performant` or `eager`; the emulation section) and `CUBLAS_WORKSPACE_CONFIG` (the results-reproducibility section, Ref 2). The implementer re-reads those sections and adds any further variable they name.

**Deliver.**
- `Candidate.effective(problem, environ) -> ArithmeticSpec` (default all unknown); cuBLASLt implements it as a pure function of `Problem` and an environment mapping, adding `algorithm`, `workspace_bytes` and `environment: tuple[tuple[str, str], ...]` of the three variables above that are set. `Dispatcher.realized` (from `#num-config-override`) fills `Realized.effective` from it and raises `TargetError` listing the violated fields when `requirement.arithmetic.violated_by(effective)` is not empty.
- A variable whose effect the documentation does not state marks the affected field unknown (Proposed), so an explicit request on that field is refused as unverifiable.

**Check.** `T krn/krn.py/tests/lib/test_lib.py`: `effective(problem_f32_native, {})` has `accumulate=f32` and an empty `environment`; with `{"NVIDIA_TF32_OVERRIDE": "0"}` a request with `product_input=tf32` (`Compute.TF32`) raises `TargetError` naming `NVIDIA_TF32_OVERRIDE`, while a `NATIVE` request succeeds and lists the variable in `environment`; with `{"CUBLAS_EMULATION_STRATEGY": "eager"}` the record lists it and an explicit `accumulate=f32` request is refused as unverifiable.

### [!] Partial reductions {#num-native-partials}
Depends: #acc-family-contract #num-native-mapping #num-effective-arithmetic
Refs: 269, 267

**Do.** Filter native algorithms by explicit accumulator requirements including split-K partial storage, distinguishing a reduced intermediate from FP8 fast accumulation and keeping ordinary native execution free of misleading warning spam.

**Needs.** `lib_cublaslt.Plan` (`MatmulPreferenceAttribute.REDUCTION_SCHEME_MASK` is set to `ReductionScheme.NONE` under `Determinism.STABLE`), `lib.py` `_warn_reduced_accumulation`, the explicit request carrier `lib.matmul(..., requirement=OperationRequirement(arithmetic=ArithmeticSpec(...)))` and `Problem.requirement` from `#num-config-override`; Ref 269 (reduction schemes: none, in place, compute type, output type) and Ref 267 (descriptor attributes including FP8 fast accumulation).

**Deliver.**
- `ArithmeticSpec.partial_storage` maps to the scheme mask: an explicit `f32` partial storage excludes the output-type scheme when the output is narrower; native allows all schemes.
- FP8 fast accumulation is the separate field `ArithmeticSpec.fast_accumulation` (never implied by native): a requirement with `fast_accumulation=True` sets the cuBLASLt `FAST_ACCUM` descriptor attribute and the effective record then reports a reduced accumulation, which an explicit `accumulate=f32` requirement does not accept.
- `_warn_reduced_accumulation` fires only for explicit non-native requests.

**Check.** `T krn/krn.py/tests/lib/test_lib.py`: the pure scheme-mask function returns all schemes for native, excludes the output-type scheme for `partial_storage=f32` with an f16 output, and `NONE` for REPEATABLE; a native f16 matmul emits no `PrecisionWarning`. Failure case, on the pure functions (no device needed): the `effective` record of an FP8 problem whose requirement says `fast_accumulation=True` reports `fast_accumulation=True` and an accumulate narrower than f32, and a requirement of `accumulate=f32` checked against it raises `TargetError` naming `accumulate`; a native FP8 problem reports `fast_accumulation=False`. CUDA row on the RTX 5080 host.

### [x] Product boundary {#num-product-boundary}
Depends: #acc-family-contract
Refs: 275

**Do.** Preserve an already computed product in its expression dtype when summing into a wider accumulator, and require explicit operand conversion to widen multiplication itself.

```python
x.sum(dtype=T.f64)             # f32 accumulation, f64 result
x.sum(acc=T.f64, dtype=T.f64)  # f64 accumulation and result
# Explicitly widen operands before a wider product; changing a result
# dtype cannot repair a previously rounded or invalid computation.
```

**Needs.** `compiler/capture.py` `Builder.fold`, `fold_cast`, `fold_term` (a widening multiply-add: it multiplies the operands in the accumulator type today, which the plan forbids), `self.fold_types`, `visit_Call`; tests that encode the old behavior in `tests/frontend/test_generics.py`: `test_sum_widens_products_before_snapshotting_terms`, rows 4 and 5 of `test_sum_accumulator_forms`, and the f16-times-f64 row of `test_accumulation_refusals`.

**Deliver.** Remove the `Mult` recursion of `fold_term`: each term is evaluated as written and converted once to the accumulator. Update the old tests: `sum((x[i] * x[i] ...), acc=f32)` with f16 operands now sums f16-rounded products (22500 rounds to 22496 in f16, so 89984); the explicit form `sum((f32(x[i]) * f32(x[i]) ...), acc=f32)` gives 90000; the mixed form `x[0] * z[0]` (f16 times f32) now raises the dtype mismatch of `*` and needs `f32(x[0]) * z[0]`; the refusal row for an f64 operand keeps asking for an explicit conversion, with the message of the multiplication.

**Check.** `T krn/krn.py/tests/frontend/test_generics.py`: the implicit f16 form gives 89984 and the explicit form 90000 on the CPU backend. Failure: the implicit mixed f16 times f32 term raises `CaptureError` matching `dtype mismatch in .*\*.*f16.*f32`.

### [~] Nonfinite normalization {#num-softmax-nonfinite .contract}
Depends: #acc-defaults-capture #acc-defaults-surface #num-zero-dynamic #num-divzero-wrapping
Refs: 315, 333, 369

**Do.** Use the accepted fail-fast default for invalid admitted normalization rows, preserving masked-value suppression and the separate structurally empty-row contract.

- An admitted NaN or an executed infinity-minus-infinity operation raises; a finite row with some -inf scores remains valid.
- Mask-all final rows raise ZeroDivisionError and empty query batches return empty arrays; empty intermediate partitions remain identities.
- Do not invent equal-weight limiting behavior for multiple positive infinities; explicit IEEE-result policies and any future limiting definition are separate admitted modes.
- Checked partial merges detect invalid operations at the semantic boundary before consumers proceed.

**Needs.**
- `compiler/capture.py` `Builder.reduction` (the `softmax`, `log_softmax` and `logsumexp` cases compose `Reduce(MAX)`, `Math(EXP)`, `Reduce(SUM)` and `Binary(DIV)`; a fully `-inf` row gives `-inf - -inf` = NaN silently today).
- The raise lowering of `#error-raise` and the device raise helper of `#num-zero-dynamic`.
- `tests/kernels/ragged.py` `softmax_rows`, `tests/compiler/test_validity.py`, `examples/working/attention/attention/01_flash_attention.py` (it masks with `-1.0e30`, not `-inf`).
- Exceptions per `#math-domain-policy`: `ValueError` for invalid input, `ZeroDivisionError` for a zero denominator.

**Deliver.**
- Checks emitted at the semantic boundary of the reduction: a NaN anywhere in the row (the row maximum is NaN) raises `ValueError`; a row maximum of `+inf` raises `ValueError` (the shift `inf - inf` executes), one `+inf` or several; a row maximum of `-inf` (every score masked) raises `ZeroDivisionError`; a finite maximum with some `-inf` scores is valid because `exp(-inf - finite)` is 0.
- Logical rows only: padded lanes and empty query batches (zero rows) raise nothing and return empty arrays.
- The failure rules in the `softmax`, `log_softmax` and `logsumexp` docstrings of `src/krn/frontend/tile.py` and `src/krn/frontend/tensor.py`, and the partial-state merge rule used by online softmax as a documented pure-Python reference in `tests/numerics/softmax_reference.py` (new): a partition with maximum `-inf` and sum 0 is the identity and never evaluates `-inf - -inf`; the merge of two states checks validity before the consumer runs. The attention kernels that use it belong to `#serve-attention-semantics`.

**Check.** `T krn/krn.py/tests/numerics/test_softmax_nonfinite.py` (new): `softmax` of `[0, -inf, 1]` is valid and its masked weight is 0; `[nan, 0, 1]` and `[inf, 0, 1]` raise `ValueError`; `[-inf, -inf, -inf]` raises `ZeroDivisionError`; a (0, 8) query batch returns an empty array; the reference merge of an identity partition with any state returns that state. CPU backend; CUDA row under `-m hardware`; the Apple GPU row joins with the Apple GPU backend (Mojo).

### [x] Decided: Acc scope {#num-decision-acc-scope .decision}

f32 reduction defaults apply to float inputs of at most 32 bits. An f64 or 64-bit integer input needs an explicit `acc=`. Integer sum and prod stay integer, with checked overflow. Taken by the manager on 2026-11-05 under the owner's rule to decide details while building; the owner may reverse it at the milestone review.

### [x] Decided: Wrapping {#num-decision-wrapping .decision}

Explicit modular arithmetic is the `krn.math.wrapping_*` family (add, sub, mul, neg, shl, cast); no flag, no wrapping type. Taken by the manager on 2026-11-05 under the owner's rule to decide details while building; the owner may reverse it at the milestone review.

### [x] Decided: Index math {#num-decision-index-math .decision}

User-written integer arithmetic is always checked; compiler-generated address math is validated once at launch. Taken by the manager on 2026-11-05 under the owner's rule to decide details while building; the owner may reverse it at the milestone review.

### [x] Decided: Padded rows {#num-decision-padded-rows .decision}

Padded rows are invalid lanes, neither evaluated nor stored; a logical row with zero valid lanes raises ZeroDivisionError. Taken by the manager on 2026-11-05 under the owner's rule to decide details while building; the owner may reverse it at the milestone review.
