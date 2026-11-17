# [~] Compiler {#m-compiler}
Gate: One validated IR and one backend contract carry every kernel to the emulator and the cuda-python backend (NVVM IR through cuda.core) with explained refusals, and no C or C++ is written or emitted (route.md, owner 2026-11-06).

**From Portable primitives.** 0.0.3 candidate: share typed primitive semantics while rejecting unavailable target guarantees.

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
13. [Milestone review](review-m-compiler.md)
14. [Compilation routes: the map, the simplification and the correctness plan](routes-simplification.md)
15. [IR levels: one IR in three legal stages](ir-levels.md)
16. [A new vendor or dialect: what it is made of and what to look for](new-vendor.md)
