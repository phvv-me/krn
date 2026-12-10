# LLVM 22.1's SPIR-V backend stops at "Unexpected integer constant pattern" at level 0

llvmlite 0.50.0 (LLVM 22.1.0), `spirv64v1.5-unknown-unknown`, codegen level 0: `UNREACHABLE` in `foldImm`
(`SPIRVUtils.cpp:1086`) for the modules of four krn tile kernels (`row_sum`, `row_argmax`, `tile_softmax`,
`tile_cumsum`). The process dies, so krn writes SPIR-V in a child process and reports the stop as a named refusal.

Seen 2026-12-10 by Lane F on loki. `reduced2.ll` (148 lines) and `mean_halves.ll` reproduce it.

## State

Not filed. Next: reduce to the constant pattern; if krn's printer writes an unusual form the SPIR-V dialect prints
around it, otherwise an issue at llvm/llvm-project.
