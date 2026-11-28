## [~] Portable atomics, warp and SIMD {#portable-intrinsics}

Owner decision of 2026-11-08 (CONTRIBUTING rule 7). `krn.atomic`, `krn.warp` and `krn.simd` are portable: each operation lowers to the native instruction where the target has it, and to a software form where it does not. A named refusal is raised only when no correct form exists. `krn.simd` holds true SIMD only. Raw vendor intrinsics live in `krn.lang.<vendor>` (#vendor-modules). `explain()` shows which path each call took. Refined just in time by its lead (lane W1).

### [ ] Coverage matrix {#intrinsics-matrix}
**Do.** A table of every atomic, warp and SIMD operation against NVIDIA and Apple: native, software, or refused (with the reason). **Deliver.** The table in the docs, generated from the catalog.

### [~] Software fallbacks {#intrinsics-fallbacks}
**Do.** Compare-and-swap loops, emulated segmented shuffles and the like, behind the same names. **Check.** One Hypothesis property per family against an independent oracle, on every device.

### [~] Examples per family {#intrinsics-examples}
**Do.** Short examples for atomics (histogram), warp (scan, votes), block barriers and SIMD bit tricks, each in the benchmark.
