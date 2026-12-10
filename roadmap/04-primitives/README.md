# [~] Portable primitives {#m-primitives}
Gate: Atomics, groups, reductions, scans and selection work on CUDA through the cuda-python backend, on the Apple GPU through Metal and on the CPU from one body each (route.md; the emulator was deleted on 2026-11-07).

## Features

1. [krn.atomics — Ordering and scope](atomics.md)
2. [krn.groups — Cooperative algorithms](groups.md)
3. [krn.math — Reductions and accumulators](reductions.md)
4. [krn.memory](memory.md)
5. [Translated references](translations-2.md)
6. [Framework memory](framework-interop.md)
7. [Schedule contracts](tuning-contracts.md)
8. [Prefix scans](prefix-scans.md)
9. [PyTorch operators](torch-operators.md)
10. [Ordered selection](ordered-selection.md)
11. [Reusable blocks](reusable-blocks.md)
12. [Block maps](block-maps.md)
13. [Portable atomics, warp and SIMD](portable-intrinsics.md)
14. [Examples](examples-2.md)
15. [Milestone review](#review-m-primitives)
16. [Random streams and distributions](random-distributions.md)

## [ ] Milestone review {#review-m-primitives .review}
Gate: Verify correctness and compilation first; optional basic timing is not profiler-backed optimization evidence, which is qualified separately in M3.
