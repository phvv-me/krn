## [~] Compiler IR {#semantic-ir}

### [x] Grammar {#ir-grammar}
Refs: 61, 32, 26

Publish a versioned textual IR grammar with typed values, shapes, effects, address spaces, numerical requirements and source spans.

### [~] Validation {#ir-validation}
Depends: #ir-grammar
Refs: 61, 32, 26

Reject invalid dominance, types, effect order, collective convergence and resource requirements before backend dispatch.

### [x] Round trips {#ir-roundtrip}
Depends: #ir-grammar
Refs: 61, 32, 26

Round-trip valid IR through parsing and serialization without losing semantics or source mappings.

### [x] Lowering contracts {#ir-lowering}
Depends: #ir-validation
Refs: 61, 32, 26

Make each lowering declare legal input operations and preserved numerical and memory guarantees before replacing the representation.

### [x] Async effects {#ir-async-effects}
Depends: #ir-grammar #memory-spaces
Refs: 61, 360, 361, 75

Represent copy issue, completion, consumer use and buffer release as distinct typed IR effects with participant scope and source spans.

- A completed copy permits its defined consumers to read; it does not complete a later matrix operation or unrelated memory writes.
- Track stage generations so a token from the previous ring-buffer lap cannot satisfy a new dependency.
- Use serialized lowering as the first semantic reference; M5 adds overlapping schedules without weakening these effects.

### [~] Bounded iteration {#iteration-bounds}
Refs: 61, 32, 26

Implement bounded iterator composition with explicit termination and evaluation order, refusing unbounded forms without a proven execution bound.

Triage, 2026-11-12: partly built. Missing: explicit evaluation order (not evidenced); a refusal case for an unbounded while.

### [~] Transpose and layout {#lesson-2-focused-2}
Depends: #layout-ir-abi #layout-cpu #layout-cuda #layout-metal
Refs: 150

Publish one focused lesson.

- Input: A=\[\[0,1,2],\[3,4,5]].
- Expected: Stored transpose=\[\[0,3],\[1,4],\[2,5]]; a view and a materialized copy have distinct ownership and stride receipts.
- Failure: Reject unsupported negative strides and overlapping writes until admitted.

State, 2026-11-13: `Tile.transpose` is built and examples 198, 535 and 635 use transposes; `tests/integration/test_transpose_views.py` passes. Open: the published lesson page.

### [x] Memory spaces {#memory-spaces}
Refs: 22, 26, 32

Model local/shared/cluster-shared/global/tensor memory, alignment and aliasing. Async copy completion is not a general memory fence.
