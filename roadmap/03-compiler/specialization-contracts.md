## [~] Hardware specialization {#specialization-contracts}
Gate: One body by default; target data and typed configuration choose legal plans.

### [x] Shared body {#specialization-config}
Depends: #num-config-snapshot #ir-grammar
Refs: 373, 65, 355, 382

Admit compile-time tile, stage and schedule fields without requiring a copy of the mathematical kernel for each backend.

- Reuse the existing Const record and bracket configuration vocabulary; validate AUTO and Schedule fields rather than introducing another launcher.
- Separate accepted input/output semantics from schedule constraints and record bounded default candidate selection.
- Use a shared helper or schedule specialization when bodies differ only in configuration; keep full family variants for algorithm changes.

### [~] Operation admission {#specialization-admission}
Depends: #num-config-override #layout-ir-abi #layout-cpu #layout-cuda #layout-metal #specialization-config
Refs: 382, 359, 360, 364, 32, 366

Validate automatic and explicit variants against the complete operation before compiling or launching.

- Check dtype combinations, shape, strides, alignment, address space, instruction availability, group participation, resource limits and numerical requirements.
- Feature flags are initial filters, not proof of a legal operation; unknown capability probes cannot count as supported.
- Preserve deterministic selection and reject ambiguous rules; do not change semantics to make a target fit.

### [~] Pinned variants {#specialization-pins}
Depends: #specialization-admission
Refs: 382, 359, 364

Apply the same admission checks to pinned variants and fail with the missing capability or input restriction before dispatch.

- Current Family.\_pinned selects by name without rechecking Rule.matches; close that gap as part of this task rather than treating an audit as hardware proof.
- Check a pin to an unsupported target, unknown variant name, changed dtype/layout and a valid pin.
- Pinning portable still respects requested arithmetic and storage requirements.

### [~] Plan explanation {#specialization-report}
Depends: #specialization-admission #specialization-budget
Refs: 382, 373, 355

Extend the existing explanation path to expose the selected algorithm, schedule, constraints and cache identity without presenting metadata as execution evidence.

- Distinguish compile-time target facts from changing runtime measurements; freeze facts and settings per launch.
- Record unsupported, unrun, compiled and executed states separately for each translated reference.
- Keep the public kernel body identical in cross-target trials and count any schedule or helper code separately.

### [~] Specializations {#specialization-budget}
Refs: 103, 105, 108, 111, 113, 118, 33, 121, 356, 358

Bound cache variants and workspace by shape, type, layout and numerical policy and safely coordinate concurrent compilation and eviction.

### [x] Named calls {#specialization-named}
Depends: #callable-typecheck-probe #callable-binding #specialization-config
Refs: 387, 389, 384

Specialize automatically from ordinary named kernel arguments, constants and constant configuration records, leaving tensor contents and ordinary scalar values as runtime operands. A constant is an argument or field that reaches a constant place and is never stored (W3, owner 2026-11-22); `Const` only pins it.

```python
# Proposed ordinary calls; no preparatory API is required.
y = transform(x, fn=square, passes=2)
z = transform(other_x, fn=square, passes=2)
# Reuse compatible code for different tensor values.
# Passing a different fn or a different constant value creates another specialization.
```

### [x] Bracket shorthand {#specialization-brackets}
Depends: #launch-shorthand-contract #specialization-named
Refs: 387

Keep brackets as shorthand for one declared configuration record or one typed Device/Launch selector, reject ambiguous mixed tuples or chained merge order, and keep ordinary named calls canonical for callable and Const specialization.

### [~] Combined choices {#specialization-combine}
Depends: #specialization-named
Refs: 389, 386

Use Python signature binding to normalize multiple named callbacks and constant records into one compilation key, rejecting unknown names, duplicate arguments and invalid static values before capture.

### [~] Shape guards {#specialization-shape-guards}
Depends: #api-shapes #specialization-combine
Refs: 386

Keep unconstrained extents symbolic and specialize only when legality or an explicit constant requires it, reporting each guard and testing reuse across compatible lengths.

### [~] Late target binding {#specialization-device-binding}
Depends: #specialization-admission #specialization-combine
Refs: 384, 179

Resolve family selection and compiler admission at each ordinary call on the selected physical device, separating reusable code artifacts from context-owned launch state.

Triage, 2026-11-12: built, its proof to redo. _BUILDS is process-wide by lowered text (backends/_cuda_python.py 80, 415), _programs is per context (cuda_backend.py 465-503), and the launcher key covers the settings snapshot and argument signature (runtime/launcher.py 319). tests/integration/test_layout_specialization.py and test_admission_repr…. Next proof: One kernel launched on each device in krn.devices() with explain() naming each device's target, admission and cache identity.

### [~] Cache budget {#specialization-cache-budget}
Depends: #specialization-budget #specialization-shape-guards
Refs: 386

Enforce a bounded specialization cache with concurrent compile deduplication and explicit exhaustion errors or legal reuse, never silently executing arbitrary Python or changing numerical settings.

### [!] Specialization cases {#specialization-scenarios}
Depends: #callable-cases #specialization-cache-budget
Refs: 385, 214, 386, 408

Compare named fused epilogues, fixed versus runtime quadrature order, attention masks and rapidly changing soft caps, recording code-cache hits separately from sparsity-plan rebuilds. Preserve the former M5 specialized-kernel case for concurrent cache population, bounded eviction and changed reproducibility settings.

### [ ] Target and dtype specialization for every kernel {#specialization-kernels}
Depends: #specialization-admission #specialization-pins
Owner, 2026-11-25: "generalize the kernel specialization system in krn to allow for easy target and dtype
specialization like others do". Four studies the same day, kept in the session's `/tmp/krn/spec/`:
- `specialization-survey.md`: 12 systems, read from installed sources.
- `krn-specialization-today.md`: krn's mechanisms, with every claim cited by file and line.
- `patterns-dense.md` and `patterns-light.md`: what the fastest KernelBench versions do that krn's do not.

**What the survey says to copy:**
- Resolve the choice at compile time and fold the dead branch (Mojo `comptime if get_gpu_target()`, CUDA.jl
  `compute_capability()`).
- A declarative per-target value table with a default and validated keys (cuTile `ByTarget(sm_100=8, default=2)`).
- Rules keyed by platform with a common fallback, added without editing the kernel (JAX
  `register_lowering(platform=)`, Triton's per-backend module map).
- A dtype-support table that fails at compile time (cuTile `_DTYPE_MIN_SM`).
- A cache key carrying the target and every specialization input.

**What it says to avoid:**
- A silent fallback (Triton's `cuda_capability_geq` is False on HIP).
- The target pinned in kernel source (every KernelBench Julia file opens with `@static if Sys.isapple()`).
- One config literal shared by all targets (167 Helion files).

**What krn lacks (G-1 to G-13 of the audit, each read in the code):**
- Kernels have no `specialize`, and `Family.Rule` has no dtype key (`frontend/variants.py:50-58`).
- No source line can name the matrix instruction: `@`, `Tile.mma` and `Tile.dot` lower alike.
- The dot gate is NVIDIA's 16x8x16 block on both dialects (`compiler/matrix.py:27`, 140-144), though Apple's unit is
  8x8.
- No body-readable fact names a target's matrix unit, and the five Apple targets share one feature set.
- `krn.lang.apple` does not exist.
- Selection is duplicated: two `specialize` forms (`_internals/operation.py:1282`, `frontend/forms.py:60`), two
  `Rule` classes that rank differently, and five vendor keying styles.
- Nothing checks that a host table covers every (target, dtype) pair.

The cost shows in KernelBench L1_001. Its `COMPUTE = T.f32` serves Apple's float32 simdgroup unit and converts
NVIDIA's bf16 operands off `mma.sync`: 41 ms against Triton's 1.6 ms on the RTX 4090.

**Design. The owner approved its syntax as proposed (2026-11-25).** The manager's rulings on the build plan
(2026-11-26), where they refine the text below:
- `static_assert`, which already exists (`frontend/kernel.py:717`), serves for `require`, so there is one spelling.
- `target.matrix_unit` names the unit krn's printer emits (`MMA_16X8X16` on NV from sm_80, `SIMDGROUP_8X8` on Apple,
  `NONE` elsewhere), and it carries the unit's block shape. There is no WGMMA value until a printer exists.
- Coverage covers the targets a backend admits (NV, Apple, CPU), checked at each device's first capture.
- `ByTarget` holds whole configuration records through the bracket shorthand. Version 1 keys by target class and NV
  minimum only.
- A specialization has no pin in version 1.
- Registering after a launch invalidates the hot path and the replay.
- The function form's 16 call sites stay as shims until S6.

**Specialize the smallest unit (owner, 2026-11-26).** "Let's try to isolate the smallest possible part that needs
that kind of specialization, and then we build a specialization only around that." A kernel stays generic. What
differs by target or dtype is reached through the smallest of three kinds:
1. A fact or a configuration, with no code. The operand type the matrix unit takes, its block shape, whether
   subnormals flush, a tile size. These are S2's facts and S4's `ByTarget` records.
2. A primitive: one small device function, specialized by target and dtype, that the kernel calls generically.
   Examples: a matrix operand conversion, a lane reduction or scan, a ballot, an atomic, a conversion to bf16 or from
   fp8 and fp4, a multiply-high, an async copy, a precise or approximate math function. krn's math functions
   (`@exp.specialize(target=...)`) and `warp.sum` (`@specialize(sum, NV, minimum=...)`) already work this way inside
   krn. S3 gives users the same on their own `@kernel` helpers, and the caller's composition key carries each
   helper's chosen route.
3. An algorithm variant, only where the structure differs. Examples: one launch with a grid barrier against two
   launches (C3), cluster shared memory against a global gather (C4), a library route. These remain `Family`
   variants, and a whole-kernel `specialize` is the last resort.

**The decorator is `.on`, and nodes form a graph (owner, 2026-11-26; built in the IL copy that day: 170 sites renamed,
levels `Apple[9]`, `NV[89]`, `NV["90a"]` with `|` and `&`, rank and dtype by annotation, the root's annotation an
assertion, ties refused naming the settling node; the internal row registration is the private `operation.add_row`).** "The word on should replace the word specialize.
Specialization is just the framework name ... the goal is to make a kernel easy to understand and minimal on the
number of tokens." A specialization is `@parent.on(condition)` on a function, and any node can be refined again, so the
nodes form a graph with one general root: `@norm.on(Apple)`, then `@apple.on(Apple[10])`. Architecture levels are
spelled by subscripting the vendor: `Apple[9]`, `NV[89]`, `NV["90a"]` (owner, 2026-11-26, after `apple.arch9` and then
`Apple(9)` the same day; brackets because pyrefly cannot type a class call that returns a condition, while a metaclass
`__getitem__` types in both checkers). A level means that architecture or newer, so a new chip takes
the newest node it qualifies for; an architecture whose features are not forward compatible (NVIDIA's `sm_90a`) is its
own exact level. Conditions combine as in Tenacity (owner, same day): `Apple[9] | NV[89]` is one node for either, and
`&` joins conditions in one node without a parent, while chaining `.on` stays the way to refine and reuse a parent. Dtypes stay type
annotations: a bare `@apple.on` over `def _(x: Tile[u8])` narrows the dtype. A node's key is its parent's key plus its
own conditions; a call takes the most specific node whose key holds; two matching nodes where neither implies the other
are refused at registration, naming the node that would settle them. Measured with kbench's token count on one tree
(root, Apple, Apple family 10, Apple u8, their meet): fully annotated named nodes 146 tokens; unannotated nodes that
inherit the parent's annotations 118; with short names and the parent called by name 112, the same as a `super`
spelling (112) and type-checked exactly; a class tree with `super().__call__` 145, whose `super()` in a diamond follows
the MRO to a sibling. Files: `/tmp/krn/spec/on-design/`.

**Families, and size as an axis (owner, 2026-11-26).** "Look at examples that are related and could be merged into a
more general kernel, then we generalize, we specialize it ... softmax uses exponentials, log softmax a logarithm ...
L1 norm, L2 norm, L3 norm ... Our specialization system should tackle multiple targets, multiple data types and
multiple input sizes ... softmax on a vector of 4 entries, a single thread can do it; if it is 1 million, we talk
about block operations, warp operations." What follows:
- Related examples become one general kernel each (normalize, map-reduce losses, scans, elementwise maps, window
  reductions, products), with the varying functions as function parameters (#callable-binding, built) and the varying
  numbers (`p` of an Lp norm) as plain arguments, inferred constants where they pay.
- Size is a specialization axis like target and dtype. The planner picks one thread, one group, one block or several
  blocks from the extent's size class, the class enters the key, and explain names it. A user pins an algorithm
  variant to a size class only through the same `specialize`, if at all.
- A families study (IL team, `/tmp/krn/il/brief-families.md`) wrote the census (169 folders in eight families) and
  prototyped the normalize and loss families. Approved by the owner on 2026-11-26: the family kernels live in krn's
  library, `normalize_rows(x, y, acc, center, by, reduce, then)` with the parts `total`, `quotient`, `minus_log`,
  `power`, `over_root` in `krn.la.lines.rows`, and `mean_of(first, second, total, scale, term)` in `krn.lib.losses`;
  each member's `_krn.py` launches the family kernel with its parts. The public `krn.lang.apple` (Metal spellings) and
  `krn.lang.nv` (PTX opcode names) names were approved in the same message.

This rests on a small helper costing nothing inside a kernel. On 2026-11-26 it did not. A tile kernel calling a
multi-statement elementwise operation lowered each local of the body as a distributed tile variable. On the M4 Pro,
Apple's `math.erf` (`math/core/erf.py:27-34`) gave 23 regions, 162 allocas and 24 passes of 32 per lane, and no wide
store (`_elementwise_loads`, `_internals/nvvm/tiles.py:2138-2164`). L1_026 gelu took 211 us at small against torch's
5.9, and overran at mid, while the same tile without erf moved 205 GB/s. The fix lowers those locals to per-element
values: a compiler lane works on it in a frozen copy.

A second defect breaks helpers' correctness, not their speed. A `@kernel` helper whose loop reassigns a parameter (a
scan's carry) loses the update across loop steps when the caller passes a literal for that argument (`T.f32(0)`).
- At 2048 x 8192 f32 with two steps, the error is the first step's sum (2106), on the M4 Pro and the CPU alike.
- A computed carry (`group.reduce(...)`) is correct.
- Repro: session `/tmp/krn/spec/rows/helper_bug_shrink.py`.

The builder fixes it in the composition, with an integration test. The cause: a parameter bound to a literal kept the
literal when the body assigned it once (`capture.py`, `assign_name`), since the binding itself was not counted. A
critic found two faults in the first fix: unannotated parameters were still wrong, and a reassignment outside any
loop now refused a compile-time capacity. The rule that remains is that a store inside a loop body makes the name a
variable.

The critic's second round checked that rule by hand on nested loops, stores under an `if`, `while` with augmented
assignment, a read before the loop, two-level helper chains and a tuple swap (the tree gave 7003 for 3007, silently).
It found three faults that predate the work:
- a `Const[...]` parameter stored in a loop is silently ignored;
- the launch path does not pass the definition site, so a held `def _` kernel runs the file's last `_` body;
- explain refuses a type parameter bound by keyword at the launch (`roles()` passes no type arguments).
All three are being fixed in the build copy. Until then the KernelBench scans keep their
one-launch bodies inline. Two kernels calling one helper with different constants and computed carries are correct
in both launch orders on the M4 Pro and the CPU, so the composition cache keeps the callers apart.

Softmax and layernorm take one launch for a row that fits one chunk:
- small: L1_023 65 to 36 us, L1_040 56 to 49 us;
- mid and kb take the split path, which is unchanged (512 rows over 2048 blocks give 4 chunks a row).

The scans got the chunk-and-join split for long rows (2026-11-26, M4 Pro, f32, mid flat in reruns). The batch-1 long
row ran:
- L1_089 1701 to 932 us;
- L1_090 2078 to 614;
- L1_091 1920 to 1146;
- L1_092 1837 to 982;
- L1_093 2552 to 1185.

A bare `math.exp` takes the approximate route on NV and Apple, since `method` defaults to approx
(`_internals/forms.py:158`). That fails E1_exp's 4 ulp at x = 20 (12 ulp). The example now asks for the precise route
and is `correct`, at 2442 us at kb against Mojo's 2430.

**Census, 2026-11-26 (session `/tmp/krn/spec/census.md`).** It read 1,504 version files in 169 folders and found
5,468 target-specific lines in the kernel languages:
- 46% spell the same thing per backend (imports, array types, launch macros, thread and barrier names), which krn
  hides.
- 47% is structure, mostly the 8x8 fragment index math and scratch epilogues around the matrix unit.
- Only 406 lines (7.4%) name a primitive.
- No matmul or convolution kernel needs a dtype branch. The dtype differences are the fp8 and fp4 codecs and the
  accumulator types, which are facts.

There are 15 primitives:
- krn has six as operations: shuffle, ballot, approximate rsqrt, fp8 and fp4 conversion, and atomic add.
- Apple's 8x8 fragment multiply, load and store are private (no `krn.lang.apple`), reached only through `@`.
- grid sync, cluster shared memory, mbarriers, bulk and async copies exist on NV only and are refused elsewhere.
- The emulated f64 and 2:4 sparse products are NV library routes.

One finding moves into the compiler, as a target's schedule rather than user code. On Apple, the Julia and Mojo
matmuls load 8x8 fragments straight from device memory with no shared tile and no barrier, and staging measured
slower there. NV stages K tiles through shared memory. krn's Apple route stages every operand through block-shared
memory (`dialect.py:485`). The planner should choose the direct fragment load on Apple.

**Primitive routes, checked 2026-11-26** (39 probe kernels printed per target, the Apple and CPU ones run on the M4
Pro; session `/tmp/krn/spec/prims/`).
- Apple runs:
  - shuffles (`air.simd_shuffle*`) and the ballot-derived votes;
  - `warp.sum` (`air.simd_sum`) and `warp.exclusive_sum` (`air.simd_prefix_exclusive_sum`);
  - 32-bit atomics, native or by CAS loop;
  - fast rsqrt, exp, sin and cos.
  - 123 of 125 related tests pass.
- NV prints the matching instructions: `shfl.sync`, `vote.sync`, `redux.sync` (sm_80), native atomics, `cvt` for fp8
  (sm_89) and fp4 (sm_100a), and `mma.m16n8k16` with `ldmatrix` for f16 `@`. Apple prints the 8x8 simdgroup load,
  multiply and store.
- Refused by name:
  - lane match on Apple;
  - 64-bit atomics on Apple;
  - `grid.sync` off NV;
  - warp reductions on the CPU, whose lane is alone.
- fp8 and fp4 compose from integer operations on Apple and the CPU.
- The public `nv.mbarrier`, `nv.bulk` and `nv.async_copy` are refused at capture on every target, NV included,
  though their printer rows exist (`asynchrony.py:23-134`). WarpSpecialized is refused as unimplemented on sm_90a and
  later.

To fix, each read in the code:
- `fast/math.py:7-8` and `catalog.py:486-488` say Apple never takes the fast forms, while exp, sin, cos and rsqrt
  print `air.fast_*`.
- The rsqrt and exp docstrings say "CPU: no backend yet", against their CPU rows.
- `atomic.plan` (`atomic.py:168`) says a CAS loop where the printer emits native `atomicrmw` (f32 max on NV and CPU,
  u32 inc on CPU).
- The CPU refusal of lane match shows the Apple note.
- `memory.py:253` claims TMA for WarpSpecialized.
- `narrow_floats.py:31-40` prints inline PTX while `atomic.py` says inline PTX is not allowed: a policy to settle.

Failing on the M4 Pro:
- `test_fast_math` expects a half operand refused, while the code converts it to f32, so the test is stale.
- `test_narrow_formats`: e8m0 gives 2^-126 where ml_dtypes gives 2^-127 in 9 cases, likely the subnormal flush.

**The design:**
1. Every `@kernel` gets `specialize`, the shape the owner gave for math functions on 2026-11-18
   (`math-surface.md`, generic kernel contract), and one form replaces the two:
   - `@matmul.specialize(target=Apple)`;
   - `@matmul.specialize(target=NV, minimum="sm_80")`;
   - `@matmul.specialize` with a dtype by annotation, `def _(a: Matrix[T.f16 | T.bf16], ...)`.
   The order of resolution: an explicit pin, then the most specific eligible specialization (architecture before
   vendor before any, a concrete dtype before a union before the generic body), then the body. An ambiguity fails at
   registration. Coverage is a build obligation: a concrete (target, dtype) the declaration admits with no eligible
   route fails to compile, and the error names the pair. Specializations may live in another module (a registry
   keyed by kernel, target and dtype), so a library adds a target without editing the kernel.
2. Compile-time target facts read in a body fold their branch and enter the cache key:
   - `target.matrix_unit`, a `MatrixUnit` enum (`SIMDGROUP_8X8`, `MMA_16X8X16`, `WGMMA`, `NONE`);
   - `target.family`, the Apple GPU generation;
   - `target.sm` inside an NV arm;
   - and `static_assert(...)`, the one compile-time assertion (no `require`, manager ruling 5).
3. Per-target and per-dtype configuration values, as `ByTarget({Apple: Tiling(...), NV: Tiling(...)},
   default=Tiling(...))` on a configuration record whose fields W3 keys by value (no `Const` needed; ruling 12 forbids a
   `ByTarget` inside a `Const` field). They are resolved at each call from the device's target and the bound
   dtypes, and replace the host tables and the tile declared twice (G-12).
4. Internals:
   - Each dialect states its matrix unit's block shape and operand dtypes, and the dot gate reads them.
   - Public instruction spelling: `krn.lang.apple` gets the simdgroup matrix operations and `krn.lang.nv` the dense
     `mma`, with `@` staying portable.
   - One `Rule` class and one key vocabulary.
   - The silently ignored arguments refuse by name (`@requires` attribute arguments, `approx`, `via` and `method` in
     Python bodies).

**Steps:**
- S1, the per-dialect matrix gate (no syntax change).
- S2, the target facts and `require`.
- S3, `specialize` on kernels, with the registry and the coverage check, unifying the two forms.
- S4, `ByTarget` values.
- S5, the vendor instruction modules.
- S6, migrate the KernelBench `_krn.py` files that hand-dispatch (18 of 171).
Each step is proven by an example on every device `krn.devices()` lists.

**Kernel patterns to adopt, ranked by folders times measured gain (`patterns-dense.md`, `patterns-light.md`):**
1. The matrix unit on the operand type, so NVIDIA's bf16 and f16 operands reach `mma.sync`.
2. A register-blocked f32 fold on NVIDIA (krn's is 7.6x behind Triton's ieee dot, and tile size is not the limiter).
3. Convolutions as an implicit GEMM: a reduction table built in setup, the gather staged, the matrix unit (every krn
   convolution is direct, and kb overruns).
4. Transposed convolutions by stride phase in one launch.
5. Setup padding in place of edge guards.
6. Depthwise tiles with a halo.
7. Long rows split in chunks and joined (cumsum is 37x torch at batch 1 on the RTX 5080).
8. One launch for rows that fit (two today, 27.7 against 18.7 us).
9. Estrin in `polyval` (Horner only today).
10. Autotuned tile choices (the schedule search, W4).

**Convolution pilot, 2026-11-26 (L1_063, M4 Pro).** The implicit GEMM is written in krn with today's features:
- a host weight matrix and a reduction table;
- a gather into a 1-D block-shared buffer viewed as a 16 x 64 tile;
- `@` on the matrix unit.

It completes the quarter-size plane in 10.5 ms, where the direct kernel overran the bound, but MLX takes 0.61 ms and
Mojo and Julia 1.9. What krn lacked, each read in the code:
- A tile gather from computed indices: a subscript takes an integer or a slice (`capture.py:2242`).
- Block-shared memory beyond rank 1 (`scopes.py:102`).
- A way to fill a staged tile without a barrier per round (`lifetime.py:97`).
- A fragment-preserving store of the accumulator to a reshaped window, since reading it any other way leaves the
  simdgroup fragments (`matrix.py:164-176`).

Also, the matrix route's block-shared budget is counted after the kernel's own arrays (`matrix.py:236-240`). These
are language items for the pattern work.

### [x] Named specialization {#decision-specialization-named .contract}
Refs: 387, 389

Use named inputs for specialization and retain single-record bracket shorthand; ordinary calls are the main API, while an explicit reusable binder is optional follow-up work.

### [x] Optional binding {#specialization-explicit-binding .research}
Depends: #callable-typecheck-probe #specialization-cache-budget
Refs: 387, 389, 384

Evaluate an explicit specialize helper only after ordinary calls and automatic caching work, comparing it with functools.partial and requiring evidence that it improves usability without weakening typing.

- This helper adds reusable binding, not a second compilation mechanism.
- ParamSpec cannot generally subtract arbitrary named parameters, so prove remaining-signature support or keep the helper deferred.
- Preserve late device selection and reject conflicting launch-time overrides if the helper is admitted.

### [x] Dot precision controls {#dot-output-contract .contract}
Depends: #acc-family-contract
Refs: 1, 173, 197, 204, 265, 268

Admit independent dot dtype and acc requests so dot(dtype=f32, acc=f32) produces an f32 partial with f32 accumulation; reject an unavailable combination and leave omitted-result or acc-only inference to its separate decision.
