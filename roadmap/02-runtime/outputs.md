## [~] krn.types.tensor — Returned arrays {#outputs}
Gate: Requires shape/type contracts and runtime ownership. Prefer returned results; explicit out remains for reuse, interop and mutation.

### [~] Define result semantics {#return-contract .contract}

Register scalars, tiles, host scalars and owned device arrays are distinct. [Public design](https://krn.dev/language/tensors/outputs/).

```python
# Proposed output allocation; current kernels still accept out.
@krn.kernel
def add_two(x: Vector[T.f32]) -> Vector[T.f32]:
    y = krn.memory.empty(x.shape, dtype=T.f32, space="global")
    for i in krn.items(x.shape[0]):
        y[i] = x[i] + 2
    return y
```

#### [x] Explicit output writes {#return-map}
Depends: #return-cpu-marshalling #return-cuda-marshalling
Refs: 7, 8

Verify the accepted returned-array affine slice using explicit output allocation and return y, leaving scalar-return lifting for a separately specified convenience.

Triage, 2026-11-12: built, its proof to redo. Examples 100 (saxpy), 105 and 525 return arrays and exit 0 on crimson, pedro-cvlab and silo in the receipts; 105 was re-run on the Mac with exit 0. The item depends on #return-cuda-marshalling (an open DECISION), so it is [~], not [x]. Next proof: Run examples 100 and 105 on each device; the grammar refusals in test_returns.py.

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; all 105 examples exit 0 on apple_m4 and neon). Examples: 100_language_write_saxpy_in_the_simt_style.py:28-34 (affine `saxpy` allocates `out = empty_like(x)` and returns it; line 53 asserts `2 * x + y` on 1000 items with a ragged tail; apple_m4, exit 0); 105_language_write_elementwise_array_kernels.py:31-36 (returned `add`; asserted at 58-59 and bit-equal on 1003 floats at 66-69; apple_m4, exit 0).

#### [x] First return slice {#return-grammar-decision .contract}
Refs: 7, 8

Use the single contiguous returned-array map as the first bounded implementation slice, preserving the broader intended whole-array and explicit in-place API; this staging choice does not replace later tuple, broadcast and reduction result contracts.

#### [x] Return grammar {#return-grammar .contract}
Depends: #return-grammar-decision #items-ownership
Refs: 7, 8

Admit one contiguous byte-addressable output whose extent follows validated input metadata, with a complete items(n) map, a unique writer per element and no data-dependent allocation or early exit; reject packed returned outputs until physical-store ownership is admitted.

#### [x] Output plan {#return-plan}
Depends: #return-grammar #return-metadata #factory-global-output
Refs: 7, 8

Build a host-side allocation plan from validated input metadata and hints, retaining shape, dtype, device, ownership and zero-work semantics without launching a kernel.

#### [x] Result handles {#return-handles}
Depends: #return-plan #return-space-contract
Refs: 7, 8

Represent launch-planned output handles and aliases in typed IR without allowing shared or register scratch to escape.

#### [x] Complete writes {#return-write-proof}
Depends: #return-grammar #items-ownership
Refs: 7, 8

Prove full output initialization for the admitted items(n) map and refuse uncertain paths with the unwritten logical region when known.

#### [~] CPU results {#return-cpu-marshalling}
Depends: #return-allocation #error-output-decision
Refs: 7, 8

Return the planned owned CPU buffers after successful execution and enforce the accepted failed-output policy.

State, 2026-11-13: `tests/integration/test_cpu_returns.py` passes (4 cases) and examples 100, 105, 169 and 175 return arrays on `neon`.

#### [~] CUDA results {#return-cuda-marshalling}
Depends: #return-allocation #error-output-decision #device-stream-validation
Refs: 7, 8

Return planned CUDA buffers with retained completion ownership and no hidden host synchronization.

Decision, 2026-11-13 (owner: follow the recommendations; releases and commits are out of scope): keep the synchronous return; checked failures surface at the call.

State, 2026-11-13: decided (synchronous return, checked failures at the call) and built: examples 100 and 105 returned arrays on the three cards in round 15. Open: a card round after the 2026-11-13 changes.

#### [-] Metal results {#return-metal-marshalling}

DEFERRED (owner, 2026-11-06): returns with the Apple GPU backend (Mojo)
Depends: #return-allocation #error-output-decision #device-stream-validation
Refs: 7, 8

Return planned Metal buffers with retained completion ownership and no hidden host synchronization.

Triage, 2026-11-12: retired. merged into return-cuda-marshalling.

#### [~] Preserve Python return {#return-python .contract}
Refs: 7

Preserve ordinary Python return semantics and support whole-array expressions such as return x.sqrt(); a return inside a loop does not emit every iteration, and an explicit mapped operation must carry its own mapping contract.

#### [x] Infer output metadata {#return-metadata}
Refs: 7, 8

Infer axes, broadcasting, dtype, layout and device before launch. Require hints when ambiguous; branch results must unify.

#### [x] Allocate once {#return-allocation}
Depends: #return-plan #return-handles #return-write-proof #return-metadata #return-space-contract #factory-empty #factory-scope #factory-global-output
Refs: 7, 8

Integrate the accepted host allocation plan, IR handles and complete-write proof so one global output is allocated per launch and scratch cannot escape.

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; two readers). Examples: 183:45-50 one output allocation per launch of 1003 floats equal to 3x (49); 183:52-59 a returned shared array and a returned register tile refused with "does not outlive the launch" (56); 105:59-82 returned output arrays asserted (59, 62-63, 69-70, 74, 78); 175:44-51 returned arrays asserted (44, 45, 50, 51); 180:48-50 returned arrays asserted. Not shown: ACCEPT. The escape claim is discriminated by the refusal at 183:56. Do clause no example measures: "one global output is allocated per launch" is evidenced only by correct returned values, since no example counts allocations. The pool and graph allocation rules are not shown (writer agrees).

#### [~] Return tuples and reductions {#return-structure .contract}
Refs: 7, 8, 318, 319

Return typed device arrays and device-resident scalar results from kernels on every target, with explicit item or transfer to obtain a Python number and ownership preserved across tuple aliases.

- Runtime numerical returns do not implicitly synchronize to Python scalars.
- Python literals, compile-time constants, shapes and device metadata remain ordinary host values where appropriate; loop bounds do not become device tensors.

#### [~] Allocation vocabulary {#return-factory}
Depends: #return-metadata
Refs: 7, 8

Use `krn.memory.empty` for storage and `krn.memory.array` for initialization. Specify copy versus view semantics. `krn.global.array` is invalid Python syntax.

#### [x] Async initialization {#return-async-copy}
Depends: #async-callbacks #async-cancel #async-threads #return-allocation
Refs: 7, 8

Specify copy completion and buffer ownership in M1, with asynchronous loading implementation deferred to M5 after events and lifetime contracts pass.

### [~] Own asynchronous results {#return-lifetime}

Retain inputs, results and scratch until completion, including cancellation and cross-stream consumers.

#### [ ] Reuse buffers {#return-pools}
Refs: 79

Free after all consumers through stream ordering or events. Validate explicit out shape, dtype, device, strides and alias rules.

Decision, 2026-11-13 (owner: follow the recommendations; releases and commits are out of scope): retire the explicit out= clause and defer pooling to the speed phase.

#### [~] Protect retained graph outputs {#return-graphs}
Refs: 80

A previous result must not silently change during replay. Choose owned results, explicit borrowed buffers or rejected concurrency.

Decision, 2026-11-13 (owner, later; replaces the same day's earlier text): keep the code. A returned array inside a graph is accepted and replays correctly on the device that records graphs (apple_m4 measured; the rejection branch of the launcher's `_returned` was unreachable), and explicit graph tensors are borrowed. Accepted when two examples that return an array from a graph replay pass.

#### [ ] Handle data-dependent shapes {#return-dynamic .research}
Refs: 7, 8

Define capacity-plus-length results and bounds in M1, deferring prefix-sum allocation implementations until M2 scan primitives and the relevant domain contracts exist.

Decision, 2026-11-13 (owner: follow the recommendations; releases and commits are out of scope): a data-dependent length returns a capacity array plus a device count, with no hidden sync.

### [x] Acceptance cases {#return-cases}
Depends: #return-map #return-pools #return-graphs #return-dynamic
Refs: 7, 8, 9

Verify M1 contiguous elementwise, broadcast, row-reduction, tuple, zero-size and explicit-out results plus rejection of unsupported views, leaving strided execution to M2 and cross-stream or graph stress to M5.

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; two readers). Examples: 101:60 (returned broadcast x + bias equals NumPy); 101:66 (row softmax within 4 float32 spacings); 101:69 (inputs unchanged); 163:45-46 (tuple members match their references); 163:48 (zero-size inputs return an empty pair); 163:54-55 (returned view of x refused at capture, "`x`" asserted). Not shown: Broadcast, row reduction, tuple, zero-size and view rejection are asserted on both devices. Not shown: explicit-out results (105 and 100 run but are not re-read here), strided, graph and cross-stream stress (M2 and M5 by the Do's own wording).

### [x] Output spaces {#return-space-contract}
Refs: 7, 8

Distinguish owned global outputs from nonescaping register and shared scratch before planning result allocation.

### [x] Iteration ownership {#items-ownership .contract}
Refs: 7, 8

Define items(n) as distributed index ownership rather than a Python host loop, with each logical output assigned once and launch geometry excluded from user indexing.

```python

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; all 105 examples exit 0 on apple_m4 and neon). Examples: 220_numerics_total_into_a_one_element_vector.py:30 and 48-49 (`atomic.add(total, 0, x[i])` inside `items(...)`; the total is asserted equal to the exact integer sum, so a missed or doubled item changes it; apple_m4, exit 0); 195_language_loop_over_a_tensor.py:25-47 (`for i in items(x)` on a vector and `for i, j in items(x)` on a 37 by 19 matrix, both asserted; apple_m4, exit 0); 105_language_write_elementwise_array_kernels.py:34-35 and 66-70 (`items` over 1003 floats, bit-equal to NumPy; apple_m4, exit 0).
# Current kernel syntax
for i in items(x.shape[0]):
    out[i] = x[i] + 2
# Thread t of T owns t, t+T, t+2*T, ... below n.
```

### [ ] Index through items, not launch geometry {#items-index-migration}
Depends: #items-ownership #tooling-example-folders

**Do.** Make every example and test kernel index its output through `items(...)` ownership instead of launch geometry, as #items-ownership requires. Found by its round-3 review on 2026-11-06.
**Needs.** The sites: about 44 in `examples/` and 135 in `tests/` index with `grid.thread_rank()` (list them with `rg -n "grid.thread_rank\(\)" krn/krn.py/examples krn/krn.py/tests`). The `items` grammar and its refusals in #items-ownership. Kernels that use launch geometry for something other than output ownership (a lane id inside a warp, a block's rank in a reduction) keep it.
**Deliver.** Each ownership site rewritten as `for i in items(n): ...` with the same outputs. A capture refusal, or a lint test in `tests/frontend`, so a new example or test that indexes an output by `grid.thread_rank()` fails with a message naming `items`.
**Check.** `rg -c "grid.thread_rank\(\)" krn/krn.py/examples` prints only the files whose use is not output ownership, each with a comment saying why. `mb run --env krn krn-test` has no new failure, and `tests/examples` passes on the lanes available. Failure case: a scratch kernel writing `out[grid.thread_rank()] = ...` is refused with the message.

### [~] Array math methods {#output-fluent-array .contract}
Refs: 234, 218

Implement return x.sqrt() as shape-preserving allocation on the input device and x.sqrt\_() as mutation of writable array storage; define aliasing, strided views, scalar domains and failure ownership before lowering.

```python
@kernel
def square_root(x: Vector[T.f32]) -> Vector[T.f32]:
    return x.sqrt()  # planned allocated output

# x.sqrt_() must update backing storage; the existing tile method
# only updates a named tile until it is stored explicitly.
```

### [~] Tile support inventory {#tile-current-scope}
Refs: 150, 64

Inventory each tile operation separately as declared, captured, emitted, compiled and device-validated; record rank limits and explicit stores so existing tile sqrt\_ is never documented as host-array mutation.

Triage, 2026-11-13 (lane runtime; owner: follow the recommendations; stays [x] until the card columns are filled): the executed-status table is generated by a script that runs each public `Tile` method (112 unique names, not 49) on each listed device and records one of executed, refused by name or compile failure (defect), per device column, never merged into one yes or no. Mac result, apple_m4 and neon, 224 cells (final run): executed 220, refused by name 4 (`fragment`, `from_fragment`, `relayout` and `cumsum` on neon, whose one-lane warp has no register layout), no compile failures: the softmax family first failed on neon with a printed-IR defect (an undefined lane count on the one-lane-warp path, plus values crossing a barrier on the host), which the cpu lane fixed so all four execute. Runners exist for every name, including `conv` with a valid weight and `pad` growing a tile; the tile-tile and tile-tensor overloads of `add`, `sub`, `mul`, `div`, `pow`, `fma` and `sum` are classified by their scalar or row form. The NVIDIA columns read card pending (silo sm_120a, pedro-cvlab sm_89, crimson sm_86). Evidence: `tests/integration/test_tile_methods.py` (14 passed, 1 failed on the neon softmax defect), `tests/integration/test_tile_method_table.py`, and the generator `/tmp/krn/lanes2/runtime/tile_table.py` with its output `tile_table_generated.md`. Next proof: round 16 on the three cards, then the cpu lane's softmax fix.

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; two readers). Examples: 168:55-58 (the lesson's literal [[0, 1, 4, 9], [16, 25, 36, 49]] through a separate output gives [[0, 1, 2, 3], [4, 5, 6, 7]], asserted at 58); 168:59 (the input is unchanged, asserted); 168:60-61 (an explicit tile store changes the input to the same values, asserted at 61); 168:64-72 (an output that is the input is refused with TypeError containing "overlaps", asserted at 68, and the input is left as it was at 72); 120:46-48 (separate output written, source unchanged); 120:52-53 (tile store changes the first four columns only); 105:63 (input unchanged after square_root). Not shown: ACCEPT. The lesson's input, expected output, unchanged input, tile-store change and the alias failure are each asserted by 168 on both devices, with 120 and 105 as independent checks. Notes only: return x.sqrt() (the returned whole-array form) is planned and not shown, as the Do says; 120 uses arange(1800) reshaped rather than the literal, so the literal case is shown only by 168.

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; two readers). Examples: 168:55-58 (the lesson's literal [[0, 1, 4, 9], [16, 25, 36, 49]] through a separate output gives [[0, 1, 2, 3], [4, 5, 6, 7]], asserted at 58); 168:59 (the input is unchanged, asserted); 168:60-61 (an explicit tile store changes the input to the same values, asserted at 61); 168:64-72 (an output that is the input is refused with TypeError containing "overlaps", asserted at 68, and the input is left as it was at 72); 120:46-48 (separate output written, source unchanged); 120:52-53 (tile store changes the first four columns only); 105:63 (input unchanged after square_root). Not shown: ACCEPT. The lesson's input, expected output, unchanged input, tile-store change and the alias failure are each asserted by 168 on both devices, with 120 and 105 as independent checks. Notes only: return x.sqrt() (the returned whole-array form) is planned and not shown, as the Do says; 120 uses arange(1800) reshaped rather than the literal, so the literal case is shown only by 168.

State, 2026-11-13: the generated table covers 112 `Tile` methods on apple_m4 and neon (220 executed, 4 refused by name; `tests/integration/test_tile_method_table.py`). Open: the NVIDIA columns.

### [x] Array and tile mutation {#lesson-1-focused-1}
Depends: #return-cases
Refs: 261

Publish one focused lesson.

- Input: x=\[\[0,1,4,9],\[16,25,36,49]].
- Expected: A separate output is \[\[0,1,2,3],\[4,5,6,7]] and x stays unchanged; an explicit tile store changes x. Returned whole-array methods remain planned.
- Failure: An unsupported output alias must fail rather than silently change allocation semantics.

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; two readers). Examples: 168:55-58 (the lesson's literal [[0, 1, 4, 9], [16, 25, 36, 49]] through a separate output gives [[0, 1, 2, 3], [4, 5, 6, 7]], asserted at 58); 168:59 (the input is unchanged, asserted); 168:60-61 (an explicit tile store changes the input to the same values, asserted at 61); 168:64-72 (an output that is the input is refused with TypeError containing "overlaps", asserted at 68, and the input is left as it was at 72); 120:46-48 (separate output written, source unchanged); 120:52-53 (tile store changes the first four columns only); 105:63 (input unchanged after square_root). Not shown: ACCEPT. The lesson's input, expected output, unchanged input, tile-store change and the alias failure are each asserted by 168 on both devices, with 120 and 105 as independent checks. Notes only: return x.sqrt() (the returned whole-array form) is planned and not shown, as the Do says; 120 uses arange(1800) reshaped rather than the literal, so the literal case is shown only by 168.
