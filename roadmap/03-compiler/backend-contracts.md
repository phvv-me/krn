## [~] Backend contracts {#backend-contracts}
Gate: Compiler selection is independent of runtime device selection; a provider name never guarantees an entire language or hardware family.

### [x] Separate layers {#backend-layers}
Depends: #arch-contract
Refs: 400, 41

Define private compiler, device-runtime and library-adapter ABCs with separate identities and a versioned registry, keeping vendor libraries out of the compiler choice namespace.

### [~] Capability admission {#backend-admission}
Depends: #ir-validation #backend-layers
Refs: 390, 384

Validate a versioned compile request containing operation, shapes, types, layouts, effects, numerics and target requirements, returning an executable artifact or a structured refusal.

### [!] Physical identity {#backend-device-identity}
Depends: #device-aliases #device-dedup #device-selection
Refs: 400, 41

Separate CPU/GPU display IDs and physical UUID/context from architecture, proving two identical GPUs remain distinct runtime devices and cannot accidentally share allocations. The current CUDA backend cache is keyed by architecture; replacing that runtime identity is required before a same-model two-GPU case can pass.

### [x] Artifact identity {#backend-artifact}
Depends: #backend-admission #backend-device-identity
Refs: 41, 399

Cache code by compiler/toolchain/source/target/semantic identity and bind modules and allocations to the actual runtime context, validating compatibility before loading.

### [x] Explicit selection {#backend-selection}
Depends: #backend-admission
Refs: 384, 179, 411, 414

Expose flat compiler and device selections accepting strings or StrEnum values, with auto using a versioned ordered policy over admitted implementations and an explicit pin failing clearly; installing another package must not change that policy or trigger unbounded first-call benchmarking.

### [x] IR boundaries {#backend-ir-boundary}
Depends: #ir-validation #backend-layers
Refs: 390, 400

Lower the common semantic IR through typed adapter passes and preserved source/effect metadata, using in-process typed records first and postponing protobuf until a real cross-process schema requires it.

### [~] Adapter conformance {#backend-conformance}
Depends: #backend-artifact #backend-ir-boundary
Refs: 397, 384

Run one common compile/execute/refusal suite for each adapter and record compile-only results separately from device execution and accuracy.

State, 2026-11-13: `tests/integration/test_backend_conformance.py` exists (2 cases; they skip on the Mac, where one backend serves each device). Open: a run where two adapters serve one target.

### [~] Upstream issues {#backend-upstream-issues}
Depends: #backend-conformance
Refs: 394, 393

For a reproduced upstream defect, search duplicates and file a minimal public issue with versions and sanitized reproducer, then retain the issue and workaround receipt without claiming fixes before retesting.

State, 2026-11-13: the `upstream-issues` skill holds the procedure; filed: astral-sh/ty#4984; ready for the owner: the Apple `interleave` report and the XPC report.

### [x] Route identity {#backend-route-identity}
Depends: #backend-layers #backend-artifact
Refs: 411, 414, 409

Record frontend revision, adapter, lowering compiler, native compiler, execution bridge, runtime and target separately in each artifact and support claim, distinguishing TileLang execution_backend from target and nested Helion compiler paths.

### [~] Tooling capabilities {#backend-tooling-contract}
Depends: #backend-admission
Refs: 417, 418, 412, 414

Admit generated-source inspection, source mapping, checked errors, device assertions, debugger attachment, profiler traces and counters independently for the actual Python launch route, rather than inheriting standalone upstream debugging support.

### [x] Scoped selection {#backend-scope-snapshot}
Depends: #backend-artifact #backend-selection
Refs: 419, 410, 411

Snapshot the compiler and semantic settings when a launch or callable specialization is prepared, with task-local scoped overrides restored on exception so concurrent asyncio tasks cannot redirect one another or mutate already queued work.

```python
# Proposed settings; optional adapters are not implemented.
with krn.configure(device=1, compiler="tilelang"):
    y = transform(x, fn=square)
with krn.configure(device=1, compiler="mojo"):
    z = reduce_rows(y)
# Both launches use the same physical device and explicit ordering.
```

### [x] Buffer bridge {#backend-buffer-bridge}
Depends: #backend-layers #backend-device-identity
Refs: 40, 410, 411

Specify a same-device A→B→A compiler handoff using compatible allocation ownership, device/context identity and stream/event ordering, rejecting unsupported views or recording an explicit copy instead of assuming DLPack guarantees no-copy interop.

### [x] Device code boundary {#backend-mixed-code .research}
Depends: #backend-ir-boundary #backend-buffer-bridge
Refs: 409, 411, 40

Keep cross-compiler composition at separate kernel launches unless a dedicated experiment proves a shared device ABI, address-space model, calling convention, synchronization semantics and linker path, and keep cross-vendor execution in an explicit device graph.

### [ ] Tile-level rows and several routes {#backend-tile-rows .research}
Owner, 2026-11-11. Study: [Haiku read-only study 2026-11-11, AIZK "krn tile IR routes"]. The IR stays tile-level through every pass (`PASSES` holds two verifiers, `passes.py:12-33`) and each printer scalarizes (`_internals/nvvm/tiles.py:609-714`, `_internals/cute/expressions.py:84-115`); cuTile prints tile calls without scalarizing (`_internals/cutile/expressions.py:80-109`). So the IR is the right contract for several lowering levels and routes. What stops a row from claiming a whole tile operation for one backend: `Services` has no tile load, store or product (`operation.py:321-377`); the only matrix product is the `Accumulate` statement (`ir.py:518`), not an expression; and the row `Key` has no backend (`operation.py:196`), so cuda-python, cuTile and CuTe all resolve to `nvvm`. cuTile and CuTe refuse `Local`, `Reduce`, `Math` and libm calls (`_internals/cutile/expressions.py:153-156`), so a matmul with a GELU epilogue reaches only NVVM (probed on sm_89, no launch).
**Proposals.** (a1) teach the cuTile and CuTe printers `Local`, elementwise libm and `Reduce`, about 60 lines, risk: numerics against `compiler/numerics.py`. (a2) a `route` in `Key` and `Rule` so a row can name a tile-level lowering for one backend, about 70 lines, risk: `resolve` is cached on `Key`, and every other backend must refuse a routed name instead of falling back silently. **Check.** One operation lowered by two routes on one card gives results within its stated contract, and the choice is visible in `explain()`.

Decision, 2026-11-13 (owner: follow the recommendations; releases and commits are out of scope): choose a1 first (cuTile and CuTe printers learn Local, elementwise libm and Reduce); a2 only when a measured tile route needs it.

### [ ] Choose a route by measured speed {#backend-route-choice}
Depends: #backend-tile-rows
Backend choice is global per configured scope today. The one measured selector is `krn.lib.Dispatcher.choose` (`lib/lib.py:471-509`): a stored winner, then the static order; measuring starts after the eighth call, a winner must beat the static pick by more than 10%, and winners are stored in `<cache>/lib_tuning.json` (`cache/tuning.py:9-42`). The kernel-schedule search in `_internals/tuning/` has no caller. **Do.** Add krn routes as candidates of the same tuner (about 40 lines), gate bit-exact contracts on each route's `guarantees`, add the backend to the fingerprint, and keep the settings scope on the timing thread. Known finding (derived from `matrix.py:110-141`, not probed): the default 16x16, `bk=8` matmul takes the fma fold and never uses the matrix unit on sm_89, so a tuner would compare fma kernels until that is fixed.
### [~] NVIDIA runtime gate for the debugger and the profiler {#backend-card-gate}
The IR snapshot guards NVIDIA's line tables and debug metadata, but cuda-gdb, compute-sanitizer and CUPTI profiling cannot run on the Mac. **Do.** A card round on silo (RTX 5080), pedro-cvlab (RTX 4090) and crimson (RTX 3090, GPU 1 only) after each generality batch: the whole suite plus examples 8xx and 9xx as a user runs them, and the collective deadlock checks. **Check.** All pass on all three cards before a batch is accepted.

Triage, 2026-11-12: built, its proof to redo. Examples 820, 905, 910, 920, 925 and 930 exit 0 on crimson, pedro-cvlab and silo in the 2026-11-11 receipts. The 2026-11-12 batch has no card round, so [~] is right. Next proof: One card round on silo, pedro-cvlab and crimson GPU 1 on the current tree, with cuda-gdb and compute-sanitizer (the manager runs it).
