## [~] Backend contracts {#backend-contracts}
Gate: Compiler selection is independent of runtime device selection; a provider name never guarantees an entire language or hardware family.

### [x] Separate layers {#backend-layers}
Depends: #arch-contract
Refs: 400, 41

### [~] Capability admission {#backend-admission}
Depends: #ir-validation #backend-layers
Refs: 390, 384

### [!] Physical identity {#backend-device-identity}
Depends: #device-aliases #device-dedup #device-selection
Refs: 400, 41

### [x] Artifact identity {#backend-artifact}
Depends: #backend-admission #backend-device-identity
Refs: 41, 399

### [x] Explicit selection {#backend-selection}
Depends: #backend-admission
Refs: 384, 179, 411, 414

### [x] IR boundaries {#backend-ir-boundary}
Depends: #ir-validation #backend-layers
Refs: 390, 400

### [~] Adapter conformance {#backend-conformance}
Depends: #backend-artifact #backend-ir-boundary
Refs: 397, 384

### [~] Upstream issues {#backend-upstream-issues}
Depends: #backend-conformance
Refs: 394, 393

### [x] Route identity {#backend-route-identity}
Depends: #backend-layers #backend-artifact
Refs: 411, 414, 409

### [~] Tooling capabilities {#backend-tooling-contract}
Depends: #backend-admission
Refs: 417, 418, 412, 414

### [x] Scoped selection {#backend-scope-snapshot}
Depends: #backend-artifact #backend-selection
Refs: 419, 410, 411

### [x] Buffer bridge {#backend-buffer-bridge}
Depends: #backend-layers #backend-device-identity
Refs: 40, 410, 411

### [x] Device code boundary {#backend-mixed-code .research}
Depends: #backend-ir-boundary #backend-buffer-bridge
Refs: 409, 411, 40

### [ ] Tile-level rows and several routes {#backend-tile-rows .research}
Owner, 2026-11-11. Study: [Haiku read-only study 2026-11-11, AIZK "krn tile IR routes"]. The IR stays tile-level through every pass (`PASSES` holds two verifiers, `passes.py:12-33`) and each printer scalarizes (`_internals/nvvm/tiles.py:609-714`, `_internals/cute/expressions.py:84-115`); cuTile prints tile calls without scalarizing (`_internals/cutile/expressions.py:80-109`). So the IR is the right contract for several lowering levels and routes. What stops a row from claiming a whole tile operation for one backend: `Services` has no tile load, store or product (`operation.py:321-377`); the only matrix product is the `Accumulate` statement (`ir.py:518`), not an expression; and the row `Key` has no backend (`operation.py:196`), so cuda-python, cuTile and CuTe all resolve to `nvvm`. cuTile and CuTe refuse `Local`, `Reduce`, `Math` and libm calls (`_internals/cutile/expressions.py:153-156`), so a matmul with a GELU epilogue reaches only NVVM (probed on sm_89, no launch).

### [ ] Choose a route by measured speed {#backend-route-choice}
Depends: #backend-tile-rows
Backend choice is global per configured scope today. The one measured selector is `krn.lib.Dispatcher.choose` (`lib/lib.py:471-509`): a stored winner, then the static order; measuring starts after the eighth call, a winner must beat the static pick by more than 10%, and winners are stored in `<cache>/lib_tuning.json` (`cache/tuning.py:9-42`). The kernel-schedule search in `_internals/tuning/` has no caller. **Do.** Add krn routes as candidates of the same tuner (about 40 lines), gate bit-exact contracts on each route's `guarantees`, add the backend to the fingerprint, and keep the settings scope on the timing thread. Known finding (derived from `matrix.py:110-141`, not probed): the default 16x16, `bk=8` matmul takes the fma fold and never uses the matrix unit on sm_89, so a tuner would compare fma kernels until that is fixed.
### [~] NVIDIA runtime gate for the debugger and the profiler {#backend-card-gate}
The IR snapshot guards NVIDIA's line tables and debug metadata, but cuda-gdb, compute-sanitizer and CUPTI profiling cannot run on the Mac. **Do.** A card round on silo (RTX 5080), pedro-cvlab (RTX 4090) and crimson (RTX 3090, GPU 1 only) after each generality batch: the whole suite plus examples 8xx and 9xx as a user runs them, and the collective deadlock checks. **Check.** All pass on all three cards before a batch is accepted.
