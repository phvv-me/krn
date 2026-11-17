## [~] One definition per operation {#op-definitions}

Owner, 2026-11-08: "I try to look at the code and all says todo()". Today a library operation such as `krn.fast.sqrt` is a typed stub whose body is `todo()`. Its real definition is spread over about five places: the capture name table, the `Fn` enum, the numerics table, one printer method per dialect (`src/krn/_internals/nvvm/dialect.py`), and the catalog facts. Adding an operation means editing all of them, and reading one tells you nothing about how it works. There are 872 `todo()` stubs.

Goal: each operation is defined in one place that says how it works, and a new operation is quick to add.

State, 2026-11-13: active: design and review accepted, migration and generality active.

### [x] Design study {#op-definitions-design}
**Do.** Owner's direction (2026-11-08): everything about an operation lives in the operation's own function, not in central compiler tables. Use `@native` for target lowerings, and dispatch per vendor in the style of `functools.singledispatch` and `patos.value_dispatch`: a generic body (plain krn code, which a krn function already is, so no separate `@composite`), then vendor specializations (`nv`, `apple`), then architecture ones, from simple to complex, resolved once per target at compile time. Inventory every `todo()` and `planned()` site first. Use typing (PEP 695, overloads) so checkers see the real signatures. The owner approved this direction and widened it (2026-11-08): the same self-defined directives and lowerings extend to numerics (each operation's strict, fast and repeatable forms), to types (each dtype's per-target lowering, layout, conversions and refusals) and to every kind of function, including operators and builtins.

Cover generated docstrings (the "Supported on" block, which still lists the deleted CPU rows), the catalog, `explain()`, and how a refusal is declared. **Deliver.** A recommendation with API sketches for `fast.sqrt` (native), `math.log1p` (composite) and a refused case, and a migration plan for the 872 stubs.

Status: D2 delivered the study and an addendum (AIZK "krn design D2" and "krn design D2 addendum"). It recommends the hybrid: family base classes, a tiny subclass per member, an instance decorator, and the plain `@operation` for generic-only functions.

Triage, 2026-11-12: accepted after an independent check. operation.py holds the directives numerics and work (line 905 on) with the other directives, forms.py holds the forms, and tests/integration/test_operations.py and test_operation_forms.py exist. The owner approved the direction on 2026-11-08 and the critic panel is [x]. Residue: the generated "Supp….

### [x] Critic panel {#op-definitions-review}
Done on 2026-11-09:
- C1, C2 and C3 reviewed the options;
- X1 synthesized the design into SPEC-v1;
- a red team reviewed v1 (3 blockers, 15 majors);
- X1 revised it into SPEC-v2, with a real-compiler capture proof;
- the red team rechecked v2.
The design: functions keyed by identity, a plain `@operation`, a ParamSpec-typed `specialize(op, Target, minimum=, requires=, binds=)`, the directives `@native`, `@only`, `@numerics` and `@work`, family directive classes, explicit refuse rows with a required instead, and one table feeding resolve, explain, the catalog and the docs. Files: /tmp/krn/X1/SPEC-v2.md, /tmp/krn/RT/RECHECK.md (the gates per batch). AIZK: "krn design X1 v2".

Panel description:
Owner, 2026-11-08: the design is the center of krn's flexibility, so critics test it against the roadmap's ideas before anything is built. Each critic has one lens, writes sketches of its hardest cases in every option, and runs both checkers on them:
- C1: new vendors and hardware (AMD, Intel, the Apple CPU, the ANE, Vulkan, matrix units, TMA, clusters);
- C2: the language roadmap (portable intrinsics with fallbacks, `krn.lang.<vendor>`, type parameters, `map`, loops, reproducibility, WorkModel FLOP counts, `explain()` and generated docs);
- C3: engineering cost (compile speed, typing, debuggability, a stranger's reading, migration risk).
A synthesis picks the strategy, which may combine several, and a final red-team review tries to break it.

### [~] Migrate the stubs {#op-definitions-migrate}
Progress (lane MG, 2026-11-09):
- P1, B0 and P3 are done and under review (RV1):
  - Rule specificity ranks vendors by MRO depth;
  - facts/intrinsics/ is deleted (238 definitions);
  - the catalog's Apple claims match the printer (cbrt, erf, erfc, erfinv, erfcinv, erfcx and hypot refused on AIR; raw SIMD NVIDIA-only);
  - explain() for fast.sqrt on Apple names llvm.sqrt.f32.
- Every step kept the checks green: 51 examples exit 0 on the Mac, ty 138, pyrefly 117.
- Manager's rulings:
  - the Supported-on docstrings and the krn.dev matrix wait for B9's single generator (the matrix file is schema v3 while the model reads v5);
  - the CPU targets stay in facts/targets.py, and the generator lists a target only once a backend serves it;
  - the device-measured matrix runs stay as historical evidence;
  - P5 (one Dtype class) moves into B8, since unifying hits an import cycle through compiler/dtypes.py's sketch layer. B8 also covers TF32, which has no value dtype, and F6 naming two formats.
- P2 and B1 built (2026-11-09):
  - the core is src/krn/_internals/operation.py (702 lines), with a registry keyed by identity and by site, and a cached resolve over the full key;
  - the visit_Call identity hook expands registered bodies at the call site with the user's span. M11 is fixed: a builtin-named user fma keeps its body;
  - the gates BL1 (digest), BL2 (_bump), MJ1, MJ6 and MJ7 are in place;
  - the generation is in Composition.key and Launcher._key;
  - evidence: tests/integration/test_operations.py, 16 tests, re-run by the manager (16 passed);
  - the other checks: krn-hardware 144, ty 138, pyrefly 117, 51 examples;
  - capture time is unchanged within noise.
  - Known gaps, unbuilt and listed in the core's docstring: module-attribute calls, aliases, receiver calls, relative imports, binary(). Native rows resolve but capture refuses them until B2.
- The red team reviewed B1 in the real code: 20 holes in 30 probes (/tmp/krn/RT/B1-REVIEW.md). MG fixed them along with RV1's P3 findings:
  - the closure digest; identity by function object through the caller's namespace; per-table versions in place of a global generation; a BoundedMap for plans;
  - the rank puts requires before minimum; literals take their parameter's dtype; recursion is detected per (operation, key); Family printing;
  - fast.div on Apple through Dialect.fast_div; PRINTED_FORMS deleted, with explain reading the dialect; one METAL_LIBM table; i16x2 as short2;
  - shared printer refusals name the dialect.
  - The manager ran tests/integration/test_operations*.py and test_printer_agreement.py: 36 passed. Other checks: krn-hardware 164, ty 138, pyrefly 117, 51 examples.
- RV2 verified the B1 fixes (/tmp/krn/RV2/GATES.md) and found N1 (a local not shadowing an operation) and N2 (a user fma replaced by the builtin). MG2 fixed both, plus M-8 and m-6, with integration cases.
- B2, part one (MG2):
  - capture lowers printed rows to `libm.<name>` intrinsics spelled by the dialect;
  - the Libm family is in place; exp, exp2, exp10, log, log2, log10, sin, cos, tan, tanh, pow and cbrt are migrated (cbrt refused on Apple, now at capture with the user's line);
  - MATH shrank from 14 entries to 4.
  - Verified by the manager: the NVVM corpus is byte-identical for all 57 examples; the user run has 51 exit 0 with the six known refusals.
  - Behavior change: a plain, non-@kernel user function called in a kernel is refused by name instead of inlined. No example broke.
- Now:
  - MG3 migrates the rest of krn.math and the scopes (sqrt, floor, ceil, trunc, saturating, wrapping, max, min, fma, bit operations and the rest), folds dispatch/registry.py into the table, makes refusals name the target, and makes explain() show emitted symbols;
  - RV3 reviews part one.
- MG3 made refusals name the target, made explain() show emitted symbols, and added the import-form identity test.
- MG4 migrated the float scalar group through `compose` (Built rows) and `FloatFamily`: sqrt, floor, ceil, trunc, recip, rsqrt, div, isnan, isfinite, copysign, ldexp and fma. It deleted 79 lines of capture special cases and fixed RV3's findings (/tmp/krn/RV3/FIXES.md):
  - NumPy tests with ULP bounds and flushed references;
  - the Apple flush table extended by measurement;
  - cross-module plain helpers expand by identity (the manager's ruling: Python semantics);
  - literals never cross kinds;
  - target-appropriate instead text;
  - Python-style local scoping;
  - explain reads backend-registered spellings.
  - Gates: krn-hardware 202, ty 138, pyrefly 117, the NVVM corpus identical, the user run 51. The manager re-ran 70 math and operation tests.
- RV4 reviewed MG4: a blocker (decorated helpers expanded without their decorator) and 7 majors (/tmp/krn/RV4/FIXES.md).
- MG5 finished B2's remainder: the integer family, wrapping_cast through binds, n-ary max and min (the builtins alias), the packed min, popc, clz, ffs, brev and sleep, and Roles declarations. It also fixed all of RV4's findings:
  - decorated helpers refused by identity;
  - flush warnings read from the table for every node kind;
  - sub and fma flush inputs;
  - IEEE docstrings restored;
  - ldexp checked by name;
  - target-aware instead text;
  - signbit in the tests;
  - literal arguments to helpers.
  - src/krn/dispatch/ is deleted (540 lines): one registry. No todo() is left in krn.math or scopes.
  - Gates: krn-hardware 223, ty 138, pyrefly 117, the NVVM corpus identical, the user run 51. The manager re-ran 92 tests.
  - todo() left in src: 587, down from 870.
- RV5 reviewed MG5. Its grid.thread_rank finding was an items-loop artifact, confirmed by the manager with a guarded SIMT probe and now covered by test_geometry.py.
- B3 done (MG6): krn.fast is 15 operations with @Fast and numerics FAST, with the accuracy text in each definition; facts/fast_math.py (531 lines), _FAST_ROWS and capture's fast branch are deleted; explain() names the emitted symbol on both targets.
- RV5's other fixes are done: sleep is a no-op on AIR; float-literal helpers work; the compat judge resolves through the operation table; the abs_diff overloads.
- Gates: krn-hardware 231, ty 138, pyrefly 117, corpus identical, user run 51.
- Open: whether libdevice has `__nv_fast_tanhf`, to check on a card.
- RV6 reviewed B3: a blocker (NVIDIA fast.tanh called the nonexistent `__nv_fast_tanhf`) and false Apple claims (/tmp/krn/RV6/FIXES.md).
- B4 done (MG7): Apple composites in plain krn code for cbrt, expm1, log1p, erf, erfc and hypot, with exhaustive float32 ULP on the M4 Pro: cbrt 0.74, expm1 4.56, log1p 3.92, erf 1.68, erfc 5.41, hypot 1.98 (sampled). Hypothesis properties are in tests/properties/test_composites.py. Example 200 passes on the Mac, so the user run is now 52.
  - Owner decision: expm1 and erfc exceed the 4-ulp target, and the error comes from the device's exp and log.
  - RV7 confirmed independently: cbrt 0.7354 and erf 1.6773, exhaustive; erfc and expm1 consistent.
  - RV7 found cbrt passing a subnormal input through, a fix queued (/tmp/krn/RV7/FIXES.md).
  - RV7's "tanh intrinsic does not exist" is refuted by card round C1.
  - Ruling: erfinv, erfcinv and erfcx are deferred. They are not exported, nothing uses them, and they stay refused on Apple with their instead.
- RV6's fixes: fast.tanh emits llvm.nvvm.tanh.approx.f; the Apple fast docstrings are measured; Apple fast uses the precise form (ruling); the flush is described as module-wide; sleep is refused on Apple (ruling); the compat analyzer probes fast.
- Card round C1 dispatched (manager, 2026-11-09, after B4): the whole suite plus every example on silo (407, 408), pedro-cvlab (1723, 1724) and crimson GPU 1 (2326, 2327). A new submit wrapper with no --fetch writes nothing in the tree (/tmp/krn/lanes/c1-submit.sh).
- C1 results:
  - the suite passed 290, failed 1 and skipped 4 on each card. The failure: NVIDIA fast.log2 exceeds the CUDA-documented bound outside [0.5, 2], 7.7e-6 at x = 0.264. Next: measure the 15 fast functions on a card and set the NVIDIA bounds from the measurements;
  - all 54 .py examples pass on all three cards;
  - the notebook rows failed only because the card runner exec'd notebook JSON; the next runner uses tests/helpers/notebook_run.
- B5a (MG8): typed receiver dispatch.
  - A method call on a Tile or float receiver resolves through an `@delegate("krn.math.<op>")` marker to the operation, for 21 Tile, 21 Tensor and 21 FloatingPoint methods.
  - `**` goes to math.pow; 12 Fn members and the dead LIBDEVICE rows are deleted; the tile `and` refusal is fixed.
  - RV7's fixes are in, including cbrt of a subnormal giving signed zero.
  - Gates: krn-hardware 245, ty 138, pyrefly 117, corpus identical, user run 52.
  - **Open: the delegated methods keep `return todo()` bodies**, because krn.math's signatures don't accept tiles. So the todo() count is unchanged, against the owner's requirement. RV8 designs the todo-free form.
- Now:
  - RV8 reviews B5a and designs methods without todo() (typed signatures that accept tiles, descriptors, or delegation bodies);
  - MG9 did B6's M-9 only: native and specialize take minimum= and requires=, and an a-suffixed minimum requires requires= (its unit test was removed 2026-11-11 under the no-unit-tests rule). It found 7 core blockers for the group migration, so B6 is split:
    - B6a: core defaults for printed rows; printed names checked against the registry; collective and impure flags from operations; admission deferring to operations; bounded loops and bitcasts in bodies. MG10 is on this now.
    - B6b: thread, grid and block.
    - B6c: warp.
    - B6d: cluster and mbarrier, with requires=CLUSTERS.
    - B6e: atomics with the Apple CAS body.
    - The corpus is checked after each.
  - B6a done (MG10):
    - the `defaults(**fills)` directive, per target, with capture.defaulted() and Aligned rows with compose_aligned;
    - printed names checked against the registry (operation.declares);
    - collective and impure flags from operations in six passes, with the catalog as fallback;
    - admission defers to operation.printed_refusal;
    - bounded loops proven in bodies.
    - **A public bitcast is missing.** Ruling: krn gets `math.bitcast(x, to=T.u32)` in B6e, for the Apple CAS float min and max.
    - Gates: krn-hardware 254, ty 138, pyrefly 117, corpus identical, user run 52.
    - Contract change under review: a declared but unspellable printed name is now refused at launch instead of at capture.
- MG11 did RV8's NEXT.md and RV9's fixes:
  - B5a: conditions take a scalar u1, tile and/or works, the pow advice, an import-time @delegate audit, one lookup;
  - overload stubs became `...`, and 19 Tile, 19 Tensor and 21 FloatingPoint methods have real `return math.NAME(self)` bodies, with krn.math gaining scalar, tile and tensor overloads;
  - B6a fixes: default fills follow the literal rule; `X | None` annotations; unspellable printed names refused at capture through register_lowers; Optional flags cross-checked; helper_barrier; NO_BACKEND text.
  - todo() counts: tile 204 to 113, tensor 171 to 74, floating 22 to 1; todo() left in src: 384, down from 870.
  - Gates: krn-hardware 261, ty 137, pyrefly 116, corpus identical, user run 52. The manager re-ran 102 tests.
  - Deviations under review: _check_shape relaxed for bodies that bound an unbounded parameter; the fast declarations shown as [X]; op typed `Callable[..., object]`.
- RV10 reviewed MG11 (/tmp/krn/RV10/FIXES.md): cfp no-op, the relaxed bound check, fast.math without overloads; the rulings: TypeVars instead of object, and every operation carries an instead.
- B5b-1 done (MG12):
  - reductions (sum, prod, mean, norm, logsumexp, max, min) are operations in frontend/reductions.py with one accumulation() policy (f16 and f32 to f32, f64 stays f64 pending the owner, integers keep their type, Acc= and D= keyword type parameters);
  - capture's reduction name lists and paths are deleted;
  - RV10's fixes: cfp refuses on the host, _bound_admits, fast.math overloads, TypeVars, seal_all at import.
  - Gates: krn-hardware 267, ty 137, pyrefly 116, corpus identical, user run 52. todo() left in src: 375.
  - Open: Tensor reductions keep the lowercase keywords and todo() bodies; reduction objects' __call__ are todo(); div and tan have no tile overloads in krn.math.
- Now:
  - RV11 reviews B5b-1, including whether f64 sums without acc= conflict with AGENTS' acc=f32 contract;
  - MG13 runs B5b-2: activations as krn.math operations, round, abs, clip, where, replace_*, Tile and Tensor pow, and the fluent forms, deleting the printer composites.
- RV11 found that the f64 and Acc= behavior had departed from the accepted numerics contract (numerics.md Q1: an f64 default acc is refused; Acc= does not change dtype). The code returns to the contract (/tmp/krn/RV11/FIXES.md). The f64 question was never open.
- B5b-2 in progress (MG13): activations, round, abs, clip, where, replace_* and pow are operations, and tile.py's todo() went from 105 to 71, tensor.py's from 73 to 39. The gate stopped at the NVVM identity probe: a plain-krn body that reads its operand twice re-ANDs the tile mask.
  - Ruling: capture binds each argument once (a let-style held value and mask), so bodies stay plain krn.
  - Ruling: f16 activations widen to f32 in the body.
  - Outcome (MG13):
    - let-binding in capture made the IR worse; a printer-side validity dedupe (nvvm/tiles.py _all) restored identity for relu, clip, where, abs, sigmoid and round;
    - gelu, silu, softplus, replace_* and example 130 differ only by removed redundant ands or loads. The manager accepts them pending a card round;
    - 26 integration cases pass on the Mac; the user run is 52.
    - The type gates are over (ty 162, pyrefly about 172), because pyrefly requires overloaded implementations to accept every overload's types.
  - MG14 proved no single-file form works: neither checker splits unions across overloads, Tensor has no arithmetic dunders, and Integer has no comparisons. It also found the 63 `raise NotImplementedError` bodies left by earlier batches, which are placeholders under another name.
  - **Owner decision (2026-11-09): stub-file typing.** `.pyi` files hold the scalar, Tile and Tensor overloads; the `.py` holds real scalar-typed krn bodies; an import-time audit keeps them in step; no placeholder bodies anywhere (CONTRIBUTING rule 7). MG15 builds it, then the RV11 fixes follow.
  - MG15's prototype (/tmp/krn/MG15/proto): importers see the .pyi overloads; the .py bodies are checked; no stub-versus-implementation complaint; decorators and capture work. But ty refuses empty or docstring-only bodies, and ty types `-x` on a bounded TypeVar as FloatingPoint.
  - Manager's rulings:
    - native-only operations get a real generic body: a portable composite where one exists (exp via exp2), otherwise `refuse_here(reason, instead)`, a NoReturn capture-time refusal;
    - FloatingPoint.__neg__ is retyped to keep the TypeVar;
    - the Integer base gains typed comparisons and negation;
    - drop `useless-overload-body = "ignore"` if the gates allow.
  - Owner, 2026-11-09, later the same day:
    - checker bugs get filed upstream with minimal reproductions;
    - a targeted ignore with a FIXME linking the upstream issue is acceptable for a function a checker gap blocks;
    - idea: a pure-Python root that runs the definitions on the host, emulation-like.
    - The manager proposes switching from stubs back to single-file overloads with issue-linked ignores (one signature list), pending the owner's go-ahead. Lane IS1 verifies the suspected bugs (ty unary minus on a bounded TypeVar; ty and pyrefly skipping union expansion in overload resolution, against the typing spec) and drafts issues in /tmp/krn/issues/; nothing is filed until the owner approves.

- Checkpoint (2026-11-09, lanes MG17 to MG20, Haiku with precise briefs, at most 2 agents):
  - single-file typing landed: an `Ordered` scalar contract (Integer and FloatingPoint compare through it), Tile and Tensor methods narrow `self` to the operation's bound, Tensor got its arithmetic dunders, bounded-union implementations, and same-shape overloads before broadcasting ones;
  - capture binds type parameters through union annotations, checks bounds (classes by subclass, concrete dtypes by equality), and checks union returns;
  - the shape check matches a scalar specialization against an elementwise union;
  - placeholders in krn.math, krn.fast and the reductions: 0 (345 left elsewhere in src, mostly Tile and Tensor operators, groups and intrinsics);
  - verified by the manager: krn-hardware 294 passed, 0 failed; ty 138 (one diagnostic over the ceiling, in example 520); pyrefly 135 (19 over, pre-existing plus pow overload pairs); the NVVM corpus differs only in 130's accepted digest; the user run is 52.
- Checkpoint (2026-11-09, lane MG21):
  - reductions return the operand's dtype; the accumulator is f32 for floats of 32 bits or fewer, f64 for f64 and the operand type for integers; `Acc=` and `D=` go through checked conversions; a float operand with an integer `Acc=` is refused by name;
  - the rest of RV11: per-site refusal text in 12 NVVM modules; the Tensor reduction stubs leave the public surface (capture cannot lower a whole-tensor reduction yet); `normalizing_accumulator` uses the one policy; `seal_all` also runs after `krn.fast` registers; dot's `Acc` is a type parameter;
  - `math.round_away` (half away from zero), native `__nv_roundf` and `air.round`; ties match NumPy on the M4 Pro;
  - the C2 test fixes: cbrt of a subnormal follows the target's flush fact; fast sin and cos cite PTX ISA 9.5 (2^-20.5 on [-2π, 2π]);
  - gates on the Mac: krn-hardware 301 passed, 0 failed; ty 138; pyrefly 135 (both sets identical to the baseline); the corpus differs only in the allowed rows; the user run is 52;
  - left open: the builtin `sum` fold keeps Python semantics (its terms' type or a named `Acc=`), as the manager ruled; block-form f64 sums still fold in f32 on NVIDIA; `round_away` is typed for floats only.
- C2 card round (2026-11-09, after MG20): all 54 examples pass on sm_120a, sm_89 and sm_86; the suite had 345 passed and 2 failed on each card, both wrong expectations fixed by MG21. C3 (after MG21) is running.
- C3 card round (after MG21): all 54 examples pass on the three NVIDIA cards; the suite had 353 passed and 1 failed (fast cos, see #math-precision-metric).
- Checkpoint (2026-11-09, lane MG22):
  - `math.where` lowers its arms as the ternary does: arms with checks capture under their side of the condition, scalar arms become an `If`, and tile-arm checks are ANDed with the arm's lanes; plain selects print as before. `where(d != 0, n // d, 0)` no longer raises;
  - packed-pair max and min (catalog-only today) and the Metal float-atomic CAS fallback use the scalar NaN-propagating predicate (`MathFunctions.pick`) instead of `llvm.maxnum`;
  - `round_away` takes its sign from `copysign(1.0, x)`, with literal-first `copysign` overloads;
  - gates on the Mac: krn-hardware 304 passed, 0 failed; ty 138; pyrefly 135; corpus and user run unchanged. C4 is running.
- C4 card round (after MG22): all 54 examples pass on the three NVIDIA cards. NVIDIA's native float atomic max drops NaN; by math-semantics rule 14, krn keeps that.
- Checkpoint (2026-11-09, lane MG24):
  - 14 public math functions: asin, acos, atan, atan2, fmod, nextafter, sinh, cosh, asinh, acosh, atanh, sinpi, cospi and tanpi. libdevice and AIR symbols cover all but NVIDIA's tanpi, which composes sinpi/cospi (4.0 ULP on the Mac path).
  - Apple's sinpi, atan and tanpi return +0 for -0. krn keeps the sign with a select (`zero_sign_kept`).
  - atan, atan2, sinpi and tanpi join the measured Apple flush table.
  - Float atomic max and min are native again.
  - Gates on the Mac: krn-hardware 318 passed, 0 failed; ty 138; pyrefly 135; corpus and user run unchanged.
  - The "Supported on" blocks for the new functions wait on compat's slow `runtime_module`, which lane MG25 fixes.
- Lane MG25: unchecked integers (math-semantics rule 6), `wrapping_*` removed, the compat speedup, and the precision benchmark importing without scipy.
- C5 (2026-11-09, silo only; other work held pedro-cvlab and crimson GPU 1):
  - all 54 examples pass on sm_120a;
  - the suite had 370 passed and 1 failed: fast cos's stated bound, which waits on the exhaustive NVIDIA precision table;
  - the 14 MG24 functions pass on NVIDIA;
  - the precision job failed at import (no scipy or torch in env krn), which MG25 fixes.
- Next:
  - B5b-3 (operators, getitem, map, to, the Tensor reductions);
  - B6b to B6e (groups, atomics, math.bitcast);
  - B7 (SIMD);
  - B8 (dtypes, numerics, operators);
  - B9 (the generator, a card round);
  - #math-coverage.

### [-] Idea: a host reference root {#op-host-reference}
Owner, 2026-11-09. Operation bodies are plain Python, so they could also run on the host, emulation-like, as a reference and oracle. This overlaps with the emulator deleted on 2026-11-07, and needs its own decision before any work.
- Remaining after B5b-2: B5b-3 (operators, getitem, map, to, the Tensor reductions and the reduction objects), B6b to B6e (groups and atomics, plus math.bitcast), B7 (SIMD intrinsics), B8 (dtypes, numerics, operators; the Dtype unification), B9 (the generator, deleting todo() and planned(), a card round).
- After that: B4 (Apple composites), B5 (375 Tile and Tensor methods, the biggest batch), B6 (groups and atomics), B7 (SIMD intrinsics), B8 (dtypes, numerics, operators; P5's Dtype unification), B9 (the generator, deleting todo() and planned(), and the card round).
- Owner question: raise against IEEE for exp, log and sin; until the owner rules, the docstrings state IEEE.
- Known gaps after B2: N3 (stale cache for late plain bindings), M-6 notebook cells, M-9 (gates B6 and B7).
Depends: #op-definitions-review. One implementer runs batches B0 to B9 in order, and one reviewer checks each batch. Each batch ends green on `krn-ci` and every working example on the Mac. The manager runs card rounds at checkpoints. **Do.** Move every operation to the chosen form, deleting `todo()` and `planned()`. A planned operation that is not built is removed from the public surface, so the code holds no empty functions. **Check.** No `todo()` left in `src/krn`; the examples and the general suite pass on NVIDIA and Apple.

Triage, 2026-11-12: retired. The item proposes operation bodies run on the host as an oracle, which is an emulator; rule 27 forbids emulators and rule 28 limits oracles to NumPy, Python integers and closed forms. The item itself asks for an owner decision (roadmap/03-compiler/op-definitions.md:216), so the owner should confirm….

### [~] Precise composites {#math-composites}
Depends: #op-definitions-design. **Do.** Define the functions Metal has no precise form of (`cbrt`, `erf`, `erfc`, `expm1`, `log1p`, `hypot`, `erfinv`, `erfcinv`, `erfcx`) as composites of defined operations, using published algorithms (fdlibm, libdevice). Use them where a target has no native precise form, and keep the native form elsewhere. Document the ULP of each per backend. **Check.** Measured ULP against a float64 reference, exhaustive over float32, within the strict contract on the M4 Pro; examples 200 and the refusal rows of `AIR_LIBM` turn into passes.

State, 2026-11-13: `krn/math/composed.py` holds the composed routes (expm1, erfc, cbrt, log1p and others) with measured bounds.

### [~] Shorter operation definitions {#op-definitions-short}
Owner, 2026-11-09: "what is refuse_here doing exactly, maybe just raise an error plainly with NotImplementedError. We should not use the name nvidia in variables and modules, lets use nv, apple, intel, amd throughout. ... cant we derive these automatically or something else, maybe using enums? It is still hard to understand all we need to do to implement a new math function ... especially when all is in a single file ... F: fp instead of F: FloatingPoint ... improve our usage of python powerful typings to make the code shorter and cleaner."
- `@delegate("krn.math.fma")` goes (owner, 2026-11-09: "why does delegate need the name inside? ... cant it know from within the function what is being called? Is this whole process really needed?"). The method body already states the call (`return math.fma(self, ...)`). Capture resolves `x.fma` to `Tile.fma` and expands its body as it expands any helper, with `self` bound to the receiver. That removes the marker, the dotted string and the import-time audit across 81 methods in tile.py and tensor.py. Done 2026-11-11 by derivation, not body expansion: `delegation.delegate_target(owner, name)` reads the method's body (`return math.<name>(self, ...)`, or a property of `krn.frontend.reductions`), proven equal to the 81 old markers (0 missing, 0 extra), with the audit moved to tests/integration/test_derived_delegation.py. Correction: a call on the host does NOT fail by itself (the name `math` is only a TYPE_CHECKING import, so the body would raise NameError); the methods bind `math` to a host stand-in that refuses by name.
- A native-only body is a plain `raise NotImplementedError`. Capture turns it into a `TargetError` whose text comes from the table (the operation, the target, the targets with a native row). No `refuse_here` strings.
- Vendors are `nv`, `apple`, `amd` and `intel` in identifiers, modules, keywords and a `Vendor` StrEnum. "NVIDIA" appears only in prose.
- Symbols are derived by a per-vendor rule (`__nv_{name}f`, `air.{name}.f32`) with a short list of exceptions. Accuracy figures come from the precision benchmark's data.
- `krn/math/` splits into one module per family. CONTRIBUTING holds a three-step recipe for a new function.
- Short bounds (`fp` and friends) and the shortest signature form both checkers accept: lane P2 probes a union-bounded type parameter, a generic `Each[F]` alias and literal-first parameters. Python's `numbers` tower can't be the static bound, since ty rejects builtin float as `numbers.Real` (typeshed). krn scalars may still subclass it, so `isinstance` works.
Order: after the unchecked-integer lane, before #narrow-formats and #math-metal41, so new functions use the new form.

Done by lane A1 (2026-11-09):
- **Vendor names.** `NV` and `nv` everywhere: the class, the vendor key, keywords (`Fast(nv=...)`), and the modules hw/devices/nv.py, lib/lib_nv.py and profile/providers/nv/. 54 mentions remain, all prose or third-party names.
- **Number sets.** `ℕ ℤ ℝ ℂ` are nested plain unions in krn.types, with `Float` = FloatingPoint and `cfp` in ℂ. `numbers.Integral`, `numbers.Real` and `numbers.Complex` are registered. Ordered and FloatingPoint gained `__pos__`, `__trunc__`, `__floor__`, `__ceil__`, `__round__`, `__floordiv__`, `__rfloordiv__`, `__mod__` and `__rmod__`.
  - Evidence: tests/typing/number_sets_bad.py (6 errors in both checkers) (the 13-case unit test of the set towers was removed 2026-11-11).
  - Ruff's PLC2401 and PLC2403 are off.
- **Native-only bodies.** All 69 are bare `raise NotImplementedError`, and `refuse_here` is deleted. Capture raises the TargetError with derived text: "{name} has no portable form, and {arch} has no native row; run it on NV or Apple".
- Gates: krn-hardware 342 passed, 0 failed; pyrefly 135; corpus and user run unchanged.
Still to do: the `@Unary`/`@Binary` classes, family files, derived symbols, `@delegate` removal, direct imports in the examples, and `Γ`.

P2's result, 2026-11-09, verified in ty 0.0.99 and pyrefly 1.4.1 with krn's real types:
- Tile and Tensor are invariant, and a TypeVarTuple can't vary, so a union-bounded single signature fails.
- What works in both checkers is a concrete class with overloaded `__call__`, used as a decorator. It needs no Protocol and no cast, and gives exact reveals.
  - `Unary` holds the three overloads (scalar, Tile, Tensor). It sets `__doc__` from the function.
  - `Binary` holds four overloads (same dtype, literal first, Tile with a literal, Tile with a scalar).
  - Each operation becomes `@Unary def tanh(x: Float) -> Float: """..."""; raise NotImplementedError` plus its native rows. Capture resolves a `Unary` instance to its function.
- The bound's short name is `Float` (`fp` is taken by krn.types' format class), next to the existing `Integer`, `sint` and `uint`, and `type Number = Float | Integer`.
- Don't put a bare bounded `F` and a Tile in one union parameter: astral-sh/ty#4984, filed 2026-11-09.

Unicode math names (owner, 2026-11-09: "we could then make our own reals type that is a union of several types just for static checkers then? We can even use the math symbol for it ... I am fine with utf-8 greek letters and general symbols ... we can use Gamma for factorial / gamma function"). Tested in Python 3.14, ty 0.0.99 and pyrefly 1.4.1:
- `type ℝ = Float | Integer | float | int` is a static-only union used as a bound (`def f[X: ℝ](x: X) -> X`). Both checkers accept it, for krn scalars and Python literals alike.
- NFKC folding: Python normalizes identifiers and attribute names, so `T.ℝ` is `T.R`, and likewise ℤ, ℕ and ℂ are Z, N and C. They live only in `krn.types` (`T.ℝ`, `T.ℤ`, `T.ℕ`, `T.ℂ`). That namespace has no `R`, `Z`, `N`, `C` or `Q` today (checked 2026-11-09) and must never get one. Type parameters named `R` elsewhere are local names and don't collide.
- The sets are plain union values, not `type` statements, so `isinstance(x, 𝕋.ℝ)` works. Each set is built from the previous one, so they nest: `ℕ = uint | int`, `ℤ = sint | ℕ`, `ℝ = Float | ℤ | float`, `ℂ = ℝ | complex` (owner, 2026-11-09: "ensure the types are contained on each other too, so all is simple and could we use isinstance(x, T.ℝ)?"). Tested 2026-11-09: runtime isinstance, `numbers` registration, bounds and isinstance narrowing all work in ty 0.0.99 and pyrefly 1.4.1.
- Preferred style: import the names directly, `from krn.types import ℝ, f32, i32` (owner, 2026-11-09), as krn's own modules already do. The 59 examples move from `from krn import types as T` to direct imports. The user run proves that capture resolves directly imported dtypes in annotations and in `.to(f32)`.
- No `𝕋` (owner, 2026-11-09: "dont use 𝕋"). Code imports names directly (`from krn.types import ℝ, f32`), or keeps `T` where a namespace is clearer.
- The sets match krn's basic types and Python's `numbers` tower, one to one (owner, 2026-11-09: "lets ensure it all matches our basic types and works well with python numbers module too"):
  - `T.ℕ = uint | int` ↔ unsigned integers, registered with `numbers.Integral`;
  - `T.ℤ = Integer | int` ↔ `numbers.Integral`;
  - `T.ℝ = Float | Integer | float | int` ↔ `numbers.Real`;
  - `T.ℂ` = krn's complex dtypes, if any, plus `ℝ | complex` ↔ `numbers.Complex`.
  The unions are what the checkers read (typeshed declares no numeric tower, so `numbers` can't be a static bound). At run time, krn's scalar ABCs register with the matching `numbers` class (`numbers.Integral.register(Integer)`, `numbers.Real.register(FloatingPoint)`), so `isinstance(x, numbers.Real)` holds for krn scalars and Python numbers alike.
  - The registered classes implement what the ABC promises: `__trunc__`, `__floor__`, `__ceil__`, `__round__`, `__floordiv__`, `__rfloordiv__`, `__mod__`, `__rmod__` and `__pos__` with host semantics (lane P2 found these nine missing).
  - Packed types register with nothing.
  - Evidence: a typing file checked by both checkers (each set accepts its members and rejects the others), and a host example showing the `isinstance` results.
- Greek letters keep their identity (Γ, π, σ, μ, λ): `math.Γ` is an alias of `math.gamma`, and `Γ(n + 1)` is n!. An alias exists only where mathematics has a standard symbol. It is the one exception to math-semantics rule 2: an alias names the same behavior, not a second one.
- Operator symbols (∑, √, ∏) aren't identifiers, so they can't be names.
- Ruff's PLC2401 (and PLC2403) are turned off for krn in its pyproject, with a comment citing this decision.

State, 2026-11-13: `refuse_here` is gone and vendors are spelled `nv`, `apple`, `amd`, `intel` in `src`. Open: the remaining shortening (enums, family files, `F: fp`).

### [~] Generality: open targets, native symbols and collective operations {#op-generality}
Owner, 2026-11-11: krn will support many vendors and architectures, and a function that one vendor has natively and others do not must need as few files and lines as possible, well typed, with no stubs. Scope for now: Apple and NVIDIA only; other vendors wait for their hardware. The function is the unit: its file holds the typed signature, the docs, a portable body in plain krn code, and its native rows per vendor; the printers and the catalog hold no per-function knowledge.
**Acceptance.** (1) Adding a vendor-native row to an existing function is one decorator of about 10 lines, in one file, with no edit to `capture.py`, `operation.py`, a printer or the catalog. (2) A function native on one vendor and composed on the other is one file. (3) A new vendor edits only its own Target, Dialect and Backend. (4) The debugger and the profiler keep working for Apple and NVIDIA after every batch (below).
**Debugger and profiler gates (owner, 2026-11-11), on every batch.** A native call carries the user's span and prints with line tables. A native collective declares its group, so the deadlock check still refuses a divergent call by name. `explain()` names the emitted symbol, and a row states its work model. Apple: the debug, device-print, Metal-debug and profile tests, and examples 820, 905, 910, 920, 925 and 930, stay green. NVIDIA: the IR snapshot guards line tables and debug metadata byte for byte, and a card round (silo, pedro-cvlab, crimson) runs cuda-gdb, compute-sanitizer and profiling before a batch is accepted.
Done (2026-11-11, krn-hardware 422 passed, 0 failed; the IR of every working example unchanged):
- **Open registration** (#op-open-registration): `Target.dialect` replaces the closed `DIALECTS` map; dialects register by name; `krn.backends.register` adds a backend after the builtins.
- **Native symbols** (#op-native-symbols): the scalar printer prints any raw symbol that a dialect declares it lowers, through `Function.invoke`, with its span. Dialect predicates: `air.` on Apple, `llvm.nvvm.redux.` on NVIDIA.
- **Integer native operands**: `printed()` no longer forces float operands for a name an operation declares.
- **Int literal bug**: a Python-`int` parameter beside a typed float no longer adopts the float (float `warp.sum` failed on every target before); an integer neighbor still adopts as before, so generated code is unchanged.
- **Collective operations** (#op-collective-operations): an operation declares `collective(Group.WARP)`, and `call_operation` records the Join from that declaration, so `warp.sum` as an operation is refused under a divergent branch exactly as before, at the call and by name. `warp.sum`, `exclusive_sum`, `argmax` and `argmin` are operations over `cg`; `block.sum` stays composed until `block.py` follows.
- **Apple fences**: `thread.fence_*` failed at pipeline creation on Apple (LLVM `fence` is rejected by the M4's compiler); the dialect now has a `fence` method that prints `air.atomic.fence(flags, order, scope)`.
### [~] Native rows for warp reductions {#op-native-rows}
Depends: #op-collective-operations
Done 2026-11-11 (Apple, M4 Pro; krn-hardware 535 passed): `warp.sum` for u32, i32, u16, i16, u8, i8 (`air.simd_sum.{s,u}.*`) and, only under `reproducibility=native`, f32 and f16; `warp.exclusive_sum` for the six integer types (`air.simd_prefix_exclusive_sum.*`); the butterfly still serves `repeatable` and `portable`; a bitwise test shows the hardware float sum equals the pairwise XOR tree with offsets 1 to 16 over 200 random simdgroups, all 32 lanes. Cost of a row: float sum 9 lines, scan 6, integer sum 6 plus an 8-line shared map, all in warp.py. NVIDIA `redux.sync` for 32-bit integers from sm_80 is written (active-lane mask, about 28 lines) and checked on NVVM text only; it waits for a card round and a re-key to a typed mask (in flight). Open: a native row's result is still the first operand's dtype, so rows whose result differs (`air.interleave`, bit counts to u32) need a result mechanism; an unannotated type parameter makes literals adopt the sibling's dtype in `operation_key` before `printed` sees them. Under `portable` the Apple launch of f32 is refused by name for float32 subnormals (a plain f32 add is refused the same way, so this predates the rows).
**Do.** Ship the first native rows through the new pattern. Apple (verified on the M4 Pro, probe 2026-11-11): `air.simd_sum.{s,u}.{i32,i16,i8}`, and `.f32`/`.f16` for floats; also `air.simd_max/min/and/or/xor.{s,u}.iN`, prefix scans `air.simd_prefix_{inclusive,exclusive}_sum.*` and `air.simd_broadcast_first.iN`. Do not use the bare names (they disagree by width). NVIDIA: `llvm.nvvm.redux.sync.add` (value, mask) for 32-bit integers from sm_80, reached through a vendor-private operation that supplies the full-warp mask, so no `defaults` extension is needed. Integers are always safe (wrapping addition is associative); floats follow #op-row-scope.
**Check.** `warp.sum` exact against NumPy on every Apple device and, in a card round, on every NVIDIA card; `explain()` names the symbol; example 925 and the collective tests stay green.
### [x] Row scope: reproducibility {#op-row-scope}
Depends: #op-native-rows
Done 2026-11-11: `Rule.reproducibility` (a frozenset of `Reproducibility`, or None for every mode; a set of all three normalizes to None) is set with a `reproducibility=` keyword on `specialize`, `native`, `compose`, `compose_aligned` and `refuse`; it is the fifth element of `_rank` and only breaks ties; `Key.reproducibility` replaces the never-used `Key.scope`, taken by `operation_key` from the same settings that build the kernel contract; the launch caches already keyed on the mode. Admission passes the kernel's own mode (`printed_refusal` and `states_target` take it as a required argument). Import and capture times unchanged. The original statement follows.
Hardware float `simd_sum` on the M4 is the pairwise XOR tree with offsets 1, 2, 4, 8, 16 (bit-identical in 1000 of 1000 random simdgroups), while krn's butterfly uses 16, 8, 4, 2, 1, so float results differ in the last bits. Under `krn.configure(reproducibility=...)` (CONTRIBUTING rule 13) a native float row is legitimate only in `native`; `repeatable` and `portable` keep the butterfly. Today `capture` never passes the scope and `_matches` never reads it (`Key.scope` exists), so no row can be restricted. **Do.** Let a row name its scope, pass the launch's mode into the key, and keep the cache exact. **Check.** Float `warp.sum` takes the native row in `native` and the butterfly in `repeatable`, on the M4; the exclusive scan's lane 0 is `-0.0` for a float sum, which the repeatable contract must account for.
### [ ] Vendor files for rows {#op-vendor-files}
Depends: #op-native-rows
Rows of vendor-specific lowering live under `krn.lang.<vendor>` (CONTRIBUTING rule 14), registered when the vendor module is imported. This retires `krn.intrinsics` (105 `todo()` stubs), `capture.raw_intrinsic` (a hard-coded `vendor != "nv"` check) and the per-family printer classes keyed by name prefix. **Check.** `krn.intrinsics` is gone and its NVIDIA SIMD instructions are vendor rows.
### [ ] Fold the catalog into the rows {#op-catalog-fold}
`facts/catalog.py` (1,023 lines) still carries per-name effect flags, vendor sets and notes beside the rows, `Fn` in `ir.py` is a third list, and `Dialect` carries capability flags (`matrix_unit`, `asynchronous`, `counting_barrier`) that duplicate `Target.features`. **Do.** One source per fact: effects and numerics on the row, capabilities on the Target. **Check.** No catalog entry names an operation; the generated docs read the rows.
### [ ] Small vector values {#op-vector-values}
`packed(lane)` is always one 32-bit word, but AIR's vector intrinsics take `<2 x i8>`, `<2 x i16>`, `<2 x i32>`. **Do** (when needed): packed dtypes of other widths (u8x2, u32x2). Needed first by `air.interleave`, which no GPU here lowers (see #math-metal41).
### [~] Typed operation forms {#op-forms}
Depends: #op-generality
Built 2026-11-11 as a proof on four operations (`src/krn/_internals/forms.py`, 72 lines): `Form(function)` stores the function and copies its docs; `Unary.__call__` has three overloads (scalar, Tile, Tensor) over `F: Float`; `Binary.__call__` has six, not four, because four cannot cover the old forms (scalar and scalar; a literal first with a scalar, a Tile or a Tensor; Tile-first and Tensor-first with a second operand of the same kind, `F` or `float`). Converted: `tanh`, `atanh`, `cos` (Unary) and `copysign` (Binary): 62 net lines out of `math/__init__.py` (13 per unary operation, 28 for copysign). Both checkers accept it with exact reveals (`tests/typing/operation_forms.py`) and reject an integer scalar and mismatched Tile/Tensor pairs (`operation_forms_bad.py`); ty 142 and pyrefly 142 unchanged; runtime test on the M4 (`test_operation_forms.py`). The registry sees through a form at three points: `operation._function`, `compiler.source.plain` and `operation_source.named_function`.
Findings that gate the rest of the conversion:
- `atan2` is not converted: its first parameter is `y`, so `Binary`'s `(x, y)` names would swap its keywords. Needs a form that keeps the operation's own parameter names.
- The second operand of the Tile and Tensor overloads is `Tile[F, *tuple[int, ...]]`, because ty rejects two TypeVarTuples in one overload (the old `copysign` overloads fail the same way); pyrefly accepts both.
- `compat/analyze.py` `_public()` uses `inspect.isfunction`, so a converted operation silently drops out of the compat probes. **Fix before converting more.**
- A whole Tensor passed to any `math.<op>` is refused by capture for every operation (the operands fall through to the f16 refusal); only the Tensor methods (`tanh_`, `cos_`) take whole Tensors. The Tensor overloads are checker-only today.
- `help(krn.math.tanh)` heads the page "Unary in module krn.math"; the docstring and signature are right.
Done 2026-11-11, second batch: `compat/analyze.py` `_public()`, `compat/docstrings.py` and the spec builder now see through a form (`forms.underlying`); the compat layer lists 86 `krn.math` operations, 15 in `krn.fast.math` and 105 intrinsics (1,697 probes), identical to the original tree (32 operations drop out if the fix is reverted). Then 34 more forms in `krn.math` (32 `@Unary`: exp, exp2, exp10, expm1, log, log2, log10, log1p, sqrt, recip, rsqrt, cbrt, erf, sin, asin, acos, atan, sinpi, cospi, tanpi, sinh, cosh, asinh, acosh, floor, ceil, trunc, round_away, relu, gelu, silu, softplus; 2 `@Binary`: fmod, nextafter) and 12 `@Unary` twins in `krn.fast.math`, converted together because example 205 asserts equal signatures. `math/__init__.py` 3,085 to 2,595 lines, `fast/math.py` 677 to 522; ty 142, pyrefly 141; example 205 exits 0; the IR of all examples differs only in `!DILocation` lines of 3 files.
Left unconverted, with reasons: `sigmoid` (ty rejects `1.0 / (1.0 + exp(-x))` against the short return type; a body change would alter IR), `abs` and `round` (integer call forms), `pow` (nine overloads), `atan2` (first parameter is `y`), `tan`, `erfc`, `hypot`, `div` (no overloads today), `isnan` and `isfinite` (bool results), `ldexp` (i32 exponent), three-operand and variadic operations, and the integer or packed ones. **Open.** A form that keeps an operation's own parameter names (for `atan2`); forms for integer and `Ordered` operations; the NVIDIA bounds of the new tests for `cbrt`, `erf`, `expm1` and `log1p` come from Apple's measured figures rounded up (looser than the measured NVIDIA ULP of 0.99, 1.35 and 0.89, so they should hold) and need a card round; Apple `round_away` returns +0.0 for -0.0 and for inputs in (-0.5, 0], as the original tree does (a non-strict xfail documents it). Then split `math/__init__.py` into one module per family (#op-definitions-short). **Check.** Done for the converted set.
