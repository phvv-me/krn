## [~] Portable atomics, warp and SIMD {#portable-intrinsics}

Owner decision of 2026-11-08 (CONTRIBUTING rule 7). `krn.atomic`, `krn.warp` and `krn.simd` are portable: each operation lowers to the native instruction where the target has it, and to a software form where it does not. A named refusal is raised only when no correct form exists. `krn.simd` holds true SIMD only. Raw vendor intrinsics live in `krn.lang.<vendor>` (#vendor-modules). `explain()` shows which path each call took. Refined just in time by its lead (lane W1).

Triage, 2026-11-12: partly built. Missing: krn.simd module (owner decision).

### [ ] Coverage matrix {#intrinsics-matrix}
**Do.** A table of every atomic, warp and SIMD operation against NVIDIA and Apple: native, software, or refused (with the reason). **Deliver.** The table in the docs, generated from the catalog.

### [~] Software fallbacks {#intrinsics-fallbacks}
**Do.** Compare-and-swap loops, emulated segmented shuffles and the like, behind the same names. **Check.** One Hypothesis property per family against an independent oracle, on every device.

Triage, 2026-11-12: built, its proof to redo. Built: float CAS loops (nvvm/atomics.py), butterfly warp sum, saturating lanes (tests/properties/test_sub_sat_avg.py covers 8-bit signed and 16-bit unsigned lanes against Python integers, which the triager missed), and segmented-shuffle emulation for AIR (nvvm/dialect.py ~485-500); the Check still…. Next proof: One Hypothesis property per family against Python integers, Fraction and NumPy: CAS-loop add against an exact sum; butterfly sum against NumPy; packed saturating add against a clamp.

### [~] Examples per family {#intrinsics-examples}
**Do.** Short examples for atomics (histogram), warp (scan, votes), block barriers and SIMD bit tricks, each in the benchmark.

Triage, 2026-11-12: partly built. Missing: each family example in the benchmark, unless the owner moves that clause.
