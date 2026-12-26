# LLVM 22.1's SPIR-V backend stops at "Unexpected integer constant pattern" at level 0

llvmlite 0.50.0 (LLVM 22.1.0), `spirv64v1.5-unknown-unknown`, codegen level 0: `UNREACHABLE` in `foldImm`
(`SPIRVUtils.cpp:1086`) for the modules of four krn tile kernels (`row_sum`, `row_argmax`, `tile_softmax`,
`tile_cumsum`). The process dies, so krn writes SPIR-V in a child process and reports the stop as a named refusal.

Seen 2026-12-10 by Lane F on loki. `reduced2.ll` (148 lines) reproduces it.

## State

The pattern (2026-12-23): an instruction on constants alone that folds to 0 (`lshr i32 15, 8`, `add i32 0, 0`, `ashr i32
2147483647, 31`) in a module that also passes `i32 0` to a coordinate as its dimension. The backend folds the
instruction itself, and `foldImm` then meets the dimension in a form it does not read. A module with only one of the two
compiles. krn runs LLVM's constant propagation (`sccp`) before the backend, and every module here compiles.

Not filed. Next: the two lines as a file of their own on the newest LLVM, then an issue at llvm/llvm-project.
