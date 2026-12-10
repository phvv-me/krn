# [~] Runtime {#m-runtime}
Gate: One portable host surface: devices, memory, launches and returned arrays behave the same on CPU, Metal and CUDA.

## Features

1. [krn.runtime](runtime-core.md)
2. [krn.types.tensor — Returned arrays](outputs.md)
3. [krn.devices](devices.md)
4. [krn.memory factories](allocation-contracts.md)
5. [Hardware admission](hardware-revalidation.md)
6. [Host launch API](launch-1.md)
7. [Launch contracts](launch-decisions.md)
8. [Owned runners](initial-runners.md)
9. [Translated references](translations-1.md)
10. [Examples](examples-m-runtime.md)
11. [Milestone review](#review-m-runtime)
12. [Launch overhead: the host path of one launch](launch-overhead.md)
13. [Grace Hopper capabilities and offloaded workloads](superchip.md)

## [ ] Milestone review {#review-m-runtime .review}
Gate: Verify correctness and compilation first; optional basic timing is not profiler-backed optimization evidence, which is qualified separately in M3.
