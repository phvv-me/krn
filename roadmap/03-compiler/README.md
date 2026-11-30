# [~] Compiler {#m-compiler}
Gate: One validated IR and one backend contract carry every kernel to the cuda-python backend (NVVM IR through cuda.core), Metal and the CPU with explained refusals, and no C or C++ is written or emitted (route.md, owner 2026-11-06; the emulator was deleted on 2026-11-07).

## Features

1. [cuda-python backend](cuda-python.md)
2. [Compiler boundaries](architecture.md)
3. [Compiler IR](semantic-ir.md)
4. [Backend contracts](backend-contracts.md)
5. [Backend diagnostics](backend-diagnostics.md)
6. [Compiler extensions](compiler-extensions.md)
7. [Hardware specialization](specialization-contracts.md)
8. [Layout lowering](layout-lowering-feature.md)
9. [Intel GPU backend](intel-gpu.md)
10. [Vendor modules](vendor-modules.md)
11. [One definition per operation](op-definitions.md)
12. [Examples](examples-m-compiler.md)
13. [Milestone review](#review-m-compiler)
14. [Compilation routes: the map, the simplification and the correctness plan](routes-simplification.md)
15. [IR levels: one IR in three legal stages](ir-levels.md)
16. [A pipeline that can be read, diffed and bisected; a Triton or C backend](pipeline-debugging.md)
17. [A new vendor or dialect: what it is made of and what to look for](new-vendor.md)

## [ ] Milestone review {#review-m-compiler .review}
Gate: Verify correctness and compilation first; optional basic timing is not profiler-backed optimization evidence, which is qualified separately in M3.
