## [~] krn.memory factories {#allocation-contracts}

### [~] Allocation owner {#allocator-contract .contract}
Depends: #device-aliases #device-dedup #device-selection
Refs: 40, 152, 154

Retain allocator provider and deleter with each allocation and keep imported buffers owned by their producer until all dependent work finishes.

Triage, 2026-11-12: partly built. Missing: allocator provider retained with each allocation (only the DLPack export registry is evidenced); the DLPack import clause belongs to #framework-memory.

Built, 2026-11-13 (lane runtime; stays [~] until the card proof): each storage on the CPU, Apple and CUDA backends carries an `Allocation` record (provider HOST, POOL, GRAPH or IMPORTED, the pool owner, and the exporter for an import; `require_pool` refuses to free an import or a foreign pool with `OwnershipError`). An import's exporter deleter runs exactly once after the last launch that reads it completes (`tests/integration/test_allocation_provider.py`, 5 passed on the Mac; the framework memory tests of lane prims-b assert the same record). Pinned-host, ROCm-pinned and CUDA-managed exports are refused by name as a pool krn cannot free into. Next proof: the CUDA records and the CUDA deleter case on silo or pedro-cvlab (the DLPack card round).

### [x] Space names {#memory-space-names .contract}
Refs: 7, 8

Normalize literal strings and StrEnum members through the same space contract and reject unknown names or data-dependent per-lane spaces.

```python
# Proposed and equivalent
space = "global"
space = krn.Space.GLOBAL
# "globla" raises a source-mapped configuration error.
```

### [~] Common factories {#memory-factory-contract .contract}

Use one factory vocabulary for empty, zeros, ones, full, eye and array while validating each device, space, shape and dtype combination.

#### [x] Uninitialized storage {#factory-empty .contract}
Depends: #allocator-contract #memory-space-names
Refs: 7, 8

Reject statically provable uninitialized reads and unwritten returned elements, checking or refusing uncertain paths rather than claiming complete static detection.

```python
# Proposed launch-planned output
y = krn.memory.empty(x.shape, dtype=T.f32, space="global")
for i in krn.items(x.shape[0]):
    y[i] = x[i] + 2
return y
```

#### [x] Initialized storage {#factory-fill .contract}
Depends: #allocator-contract #memory-space-names #factory-empty
Refs: 7, 8

Initialize global storage before its consumer launch, shared storage before a uniform group barrier and register storage within its owning lane, using explicit element conversion.

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; all 105 examples exit 0 on apple_m4 and neon). Examples: 220_numerics_total_into_a_one_element_vector.py:28,36 and 49, 54 (`full(1, 0, dtype=T.u32)` starts the total and count at 0 before the atomic adds; asserted equal to NumPy sums); 420_threads_reduce_a_block_through_shared_memory.py:33-45 (`shared_array(T.f32, 256)` written, then `block.sync()` before any read) with sums asserted at 74; 210_numerics_sum_rows_with_explicit_accumulators.py:34-35 (register `zeros(T.f32, 1, 1)` is the start of `+=`; asserted at 87-94 and 100). Not shown by an example: Explicit element conversion is shown by 210:50-52 (`zeros(T.f16, 1, 1)` with D=T.f16, asserted at 94). Accepting the global, shared and register clauses.

#### [x] Identity storage {#factory-eye .contract}
Depends: #allocator-contract #memory-space-names #factory-fill
Refs: 7, 8

Define eye for rectangular rank-two shapes with a diagonal offset and reject unsupported rank, resource extent or address space.

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; all 105 examples exit 0 on apple_m4 and neon). Examples: 125_language_view_a_transpose_without_copying.py:40-46 (`device.from_numpy(a).T` is a view: strides asserted equal to `a.T.strides` at 42, values at 43 and 46); 555_tiles_transpose_and_choose_a_layout.py:43-51 (`x.T` keeps the reversed strides and `x.T.copy()` is dense, both asserted at 50-51, values at 48-49); 152_language_read_a_tensor_layout.py:36-46 (contiguous array and its `.T` differ in layout; the view is refused by name with LayoutError). Not shown by an example: Accepting the copy-versus-view clause. Destination device and completion semantics are covered only by 000, 800 and 801 (completion via device.record()) and are not in the three examples above.

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; two readers). Examples: 628:26-30 and 47-52, kernel eye(T.f32, 7, 7, offset=1) equals np.eye(7, 7, 1) bit for bit (52) on both devices; 628:33-37 and 53-55, eye(T.f32, 4, 6, offset=-1) equals np.eye(4, 6, -1) (55); 628:40-44 and 58-64, eye given a space argument refused with CaptureError whose text contains "space" (61); if the call were admitted, the else branch raises at 64; 825:50-53 and 87, host krn.eye(2, 3) on each device equals np.eye(2, 3) and keeps the dtype (52-53). Not shown: ACCEPT. The mapper's "no example calls eye(" is wrong (825). Do clauses no example shows: the rank refusal and the resource-extent refusal (both named in the Do; the writer also lists them as not shown). The address-space assert is loose ("space" in the text), but an admitted space argument would fail at 64.

#### [~] Input storage {#factory-array .contract}
Depends: #allocator-contract #memory-space-names #factory-empty
Refs: 7, 8

Make array construction state copy versus view, destination device and completion semantics instead of hiding transfers behind a shared address-space name.

#### [~] Torch-like host factories {#host-factories}
Depends: #factory-array #allocator-contract
Refs: 7, 8

Owner, 2026-11-13: make host tensor creation like torch. `device` and `dtype` are optional keywords on top-level `krn.tensor`, `krn.zeros`, `krn.ones`, `krn.full`, `krn.eye`, `krn.empty`, `krn.arange` and the `*_like` forms, instead of a method on the device; `from_numpy`, `from_dlpack` and the device-first factory methods (`device.zeros(dtype, shape)`) are removed (backward compatibility is ignored; one way to do it).

**Do.**
- `krn.tensor(obj, dtype=None, device=None, copy=None)` builds a `Tensor` from a Python scalar or nested sequence (dtype inferred as torch does: float32 for floats), an object with `__dlpack__`, `__array_interface__` or `__array__`, `__cuda_array_interface__`, or the buffer protocol (`memoryview`, `bytes`, `array.array`); NumPy is one case, not the only one.
- `krn.zeros(shape, dtype=None, device=None)`, `krn.ones`, `krn.empty`, `krn.full(shape, fill, dtype=None, device=None)`, `krn.eye(n, m=None, dtype=None, device=None)`, `krn.arange(start, stop=None, step=1, dtype=None, device=None)` and `krn.zeros_like(x, dtype=None, device=None)` (and `ones_like`, `full_like`, `empty_like`). `dtype=None` is f32 for floats, i64 for integers where the data is Python integers (as torch), and the source's own dtype for an array-like.
- `device=None` is `default_device()`: the device of an enclosing `with device:` scope (`current_device`), else `krn.device()`, which honors `KRN_TARGET`. A `Device` or a selector is accepted.
- The names already exist at the root as in-kernel factories: `krn.zeros(dtype, *extent)` and `krn.eye(dtype, rows, cols)` make register tiles, `krn.full` also makes a returned array in a kernel body (`full(shape, value, dtype=...)`), and `krn.arange(extent, axis)` makes lane indices; their Python bodies today only raise on the host ("use device.full"). Ruling, 2026-11-13: one name, two contexts, no renames and no churn at the roughly 1000 kernel call sites. Inside a `@kernel` capture lowers the call exactly as today. Outside a kernel the Python body runs and is the torch-like host factory: its first positional argument is a shape (`int` or `tuple`), or the extent or fill value for `arange`, `full` and `eye`, with `dtype` and `device` as keywords. The overloads for the two contexts are distinct by that first argument, as `full` already distinguishes `shape_or_dtype`. A call whose first argument is a dtype or selector on the host raises a `TypeError` naming the tile form's kernel-only meaning and the host form.
- Ruling, 2026-11-13 (a trap found by bug lane b2: `krn.tensor(np_array, device=cpu)` aliased the NumPy array, so examples that reuse the host array had to pass `copy=True`): `krn.tensor` is like `torch.tensor` and copies by default (`copy=None` means copy); a new `krn.asarray(obj, dtype=None, device=None)` is like `torch.as_tensor` and returns a view when the device and the protocol can (DLPack on apple_m4 needs whole 16384-byte pages) and copies otherwise, and the allocation record says which; `copy=True` always copies on both; `copy=False` raises a `TargetError` naming why a view is impossible. Positive-strided and Fortran-ordered producers are accepted, and a layout-normalizing copy is documented in the record, never silent. A producer on another device is refused by name (`PlacementError`); an unsupported object raises a `TypeError` listing the protocols tried.
**Deliver.** The functions in `krn` (one implementation each, the per-protocol readers private functions of one module in `krn/_devices`), the device-first methods, `from_numpy` and `from_dlpack` deleted with every call site in `src`, `examples` and the docs moved to the top-level forms, and the allocation record's `Provider` extended with the route taken.
**Check.** Two or more working examples build tensors with `krn.tensor` from a nested list, a NumPy array, a strided and a Fortran-ordered view, a DLPack producer and a `memoryview`, and with `krn.zeros`, `krn.full`, `krn.eye` and `krn.arange` with and without `device=` and `dtype=`, on `apple_m4` and `neon`, assert contents against NumPy, and print the route taken. Failure cases: `copy=False` on a strided view raises `TargetError`, an object with no protocol raises `TypeError`, a host factory inside a kernel raises the capture error.

State, 2026-11-13: built on the Mac (`src/krn/runtime/factories.py`; `from_numpy`, `from_dlpack` and the device-first methods removed; about 1200 call sites moved; example 825; kernel IR unchanged on a sample of ten). `krn.tensor` copies and `krn.asarray` views. Open: an independent verification by two examples per factory, the CUDA routes on a card, and `__cuda_array_interface__`.

#### [~] Storage lifetime {#factory-scope .contract}
Depends: #allocator-contract #memory-space-names #factory-empty
Refs: 7, 8

Hoist global outputs to one allocation per launch and limit shared storage to one group and registers to their owning lanes without escape.

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; all 105 examples exit 0 on apple_m4 and neon). Examples: 305_diagnostics_read_compile_errors.py:156-158 (a 4-stage 128 by 128 by 64 GEMM needs 131072 bytes of shared memory and is refused on sm_89 and sm_120a with 101376 named and stages=AUTO suggested); 645_dense_pipeline_gemm_with_async_copies.py:112-114 (WarpSpecialized refused before launch, text asserted). Not shown by an example: Accepting the resource and schedule refusals. Not exampled: tensor-memory refusals (no example uses tensor memory) and shared-memory dtype refusals. 820 logs FeatureUnavailable notices (one on apple_m4 in the sweep) but asserts no warning text, so the warnings clause is not checked.

#### [~] Unsupported storage {#factory-capability .contract}
Depends: #allocator-contract #memory-space-names #factory-fill #factory-eye #factory-array #factory-scope
Refs: 7, 8

Reject explicitly unsupported tensor-memory, shared-memory dtype or resource requests and issue performance warnings only for semantically equivalent admitted implementations.

### [x] Global output capability {#factory-global-output .contract}
Depends: #allocator-contract #memory-space-names
Refs: 7, 8

Validate one launch-planned global allocation against shape, dtype, device capacity and initialized-result requirements without depending on other initializer factories.

### [x] Startup settings {#allocator-env .contract}
Refs: 152, 153, 154

Document versioned PyTorch and JAX allocator recipes without changing their environment on krn import or pretending startup-only choices are mutable per launch.

### [~] Upload lifetime {#upload-lifetime-audit .verify}
Depends: #async-callbacks #async-cancel #async-threads #device-cache
Refs: 79, 103, 121

Retain the actual contiguous upload temporary through completion and order allocation before a copy on a different stream.

Triage, 2026-11-12: built, its proof to redo. cuda_backend.py from_numpy keeps the host array until completion (keep_launch, line 585) and copy_bytes orders against the producer on another stream (lines 589-611, docstring NEEDS CUDA RUN); Metal from_numpy copies at once (metal_backend.py 579-591) and Metal copy_bytes is refused by name. The co…. Next proof: Integration case on each device: from_numpy of a strided view, drop the host array, sync, compare. Then copy_bytes across two streams, compare.

### [~] Unified addressability {#memory-unified}
Refs: 63, 103, 105, 113

Separate ownership, accessibility, residency and coherence. Unified memory does not promise zero-copy speed. [Public guide](https://krn.dev/language/memory/).

Decision, 2026-11-13 (owner: follow the recommendations; releases and commits are out of scope): deferred to a later milestone; M2's gate is explicit device memory on every device.

State, 2026-11-13: superseded in direction by #apple-shared-alloc (owner, 2026-11-13: build shared allocation across the Apple CPU, GPU and NPU); the deferral of D5 no longer holds for Apple. The four child items are rewritten against that item when it starts.

State, 2026-11-13: direction changed (owner, 2026-11-13): shared allocation across the Apple CPU, GPU and NPU is to be built as #apple-shared-alloc; `memory-probe` is active (`test_memory_probes.py` passes).

#### [~] Probe capabilities {#memory-probe}
Refs: 63, 103, 105, 113

Distinguish explicit device, managed, system-memory and hardware-coherent access. Probe runtime/OS capabilities rather than GPU brand.

#### [-] Preserve ordering {#memory-order}
Refs: 63, 103, 105, 113

Shared addresses do not remove dependencies, synchronization or atomic scopes. Reject forbidden concurrent access.

Decision, 2026-11-13 (owner: follow the recommendations; releases and commits are out of scope): deferred with memory-unified.

Retired, 2026-11-13: folded into #apple-shared-alloc (owner, 2026-11-13), whose Check carries ordering by events.

#### [-] Offer residency hints {#memory-residency}
Refs: 63, 103, 105, 113

Prefetch and advice are performance hints. Measure page faults, migrations, oversubscription and peer ownership separately from kernel time.

Decision, 2026-11-13 (owner: follow the recommendations; releases and commits are out of scope): deferred with memory-unified; the hint API stays vocabulary only.

Retired, 2026-11-13: folded into #apple-shared-alloc; residency hints return with the speed work.

#### [-] Make fallback explicit {#memory-fallback}
Refs: 63, 103, 105, 113

Automatic selection may use transfers when semantics permit. An explicit unsupported coherence/system-atomic requirement raises an error.

Retired, 2026-11-13: folded into #apple-shared-alloc: a device that cannot alias the buffer raises by name.

#### [-] Test access transitions {#memory-um-cases}
Refs: 63, 103, 105, 113, 9

Host writes before launch, reads after completion, migration, read sharing, alternating writers, peer access, oversubscription and host-buffer lifetime.

Decision, 2026-11-13 (owner: follow the recommendations; releases and commits are out of scope): deferred with memory-unified.

Retired, 2026-11-13: folded into #apple-shared-alloc, whose examples are the access-transition cases.
