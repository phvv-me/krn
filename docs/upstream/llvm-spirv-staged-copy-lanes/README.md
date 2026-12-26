# A transposed copy staged in shared memory loses the lanes above 64 at codegen level 2 (LLVM SPIR-V or Intel IGC)

llvmlite 0.50.0 (LLVM 22.1.0) writing SPIR-V at codegen level 2, built by Intel's compute runtime 26.44.40734.8
(IGC 2.43.9) for the Arc Pro B70: `copy_matrix` with a 128-lane staged transposed copy fails 11 cases of
`test_tensor_copy`, with a fresh writer process a module; the same module written at level 0 passes all 25.
Whether LLVM's output or IGC's reading of it is wrong is not settled.

Seen 2026-12-10 by Lane F on loki. `copy_matrix.128.ll` is the module.

## What krn does

The level_zero backend writes SPIR-V at level 0 (`339c74e5`) and leaves optimization to IGC.

## State

Not filed. Next: `spirv-val` and `spirv-dis` of the level-2 binary, and the same binary through another SPIR-V
consumer, to say whose bug it is.
