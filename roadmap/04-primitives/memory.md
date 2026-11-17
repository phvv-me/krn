## [~] krn.memory {#memory}

### [~] General intrinsic dispatch {#memory-dispatch}
Refs: 22, 26, 32

Finish half/bfloat packed types, SIMD general names, symbolic overload ties, honest cost labels and constant/address-space facts.

Triage, 2026-11-12: partly built. Missing: SIMD general names; alias facts.

#### [x] Packed types {#dispatch-packed}
Refs: 22, 26, 32

Resolve packed operand storage and logical element types without implicit reinterpretation.

#### [~] SIMD names {#dispatch-simd}
Refs: 22, 26, 32

Map generic SIMD intrinsics to explicit target capabilities and typed signatures.

State, 2026-11-13: `krn.simd` maps `saturating_add`, `saturating_sub`, `abs_diff`, `neg` and the dot products to typed signatures with per-target rows.

#### [x] Overload resolution {#dispatch-overloads}
Refs: 22, 26, 32

Choose intrinsic overloads from typed operands and emit precise ambiguous or missing-overload errors.

#### [x] Cost labels {#dispatch-cost}
Refs: 22, 26, 32

Label native and composed intrinsic paths without presenting a static estimate as a measured timing.

#### [x] Constant facts {#dispatch-constants}
Refs: 22, 26, 32

Propagate proven constant facts through lowering without assuming runtime values are static.

#### [~] Address spaces {#dispatch-addresses}
Refs: 22, 26, 32

Preserve alignment, alias and address-space facts across intrinsic dispatch.

### [x] Packed formats {#memory-formats}
Refs: 22, 26, 32

Finish sub-byte layouts and AMD FNUZ conversions; distinguish storage, conversion, arithmetic and matrix-product support.

### [~] Shared tensors and layouts {#memory-shared-layout}
Refs: 64, 65, 71

Infer correct layouts first. Separate logical shape, distribution across threads and shared-memory swizzle.

Triage, 2026-11-12: built, its proof to redo. compiler/layout.py keeps shape, lane distribution and padding or swizzle as separate values (lines 1-3); compiler/thread_map.py:98-99 reports bank conflicts with the SharedLayout.infer hint; tests/integration/test_layout_specialization.py and examples 550 and 560 exist. Next proof: Profile bank conflicts for 550 and 560 on sm_120a and assert the conflict-free layout in the example.

#### [x] Bound shared lifetime {#memory-shared-life}
Refs: 64, 65, 71

Prefer lexical/liveness ownership to mandatory manual free. Wait for consumers and pending copies before reuse; scratch cannot escape as an output.

#### [!] Compare staged examples {#memory-layout-cases}
Refs: 64, 65, 71, 9

Build staged copy and ragged matmul with inferred/explicit layouts. Compare Tilus and TileLang; measure bank conflicts, alignment and register pressure.
