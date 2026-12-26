# LLVM 22.1's SPIR-V backend ends the process on `bfloat` without SPV_KHR_bfloat16

llvmlite 0.50.0 (LLVM 22.1.0), `spirv64v1.5-unknown-unknown`: a module that uses `bfloat` without the
SPV_KHR_bfloat16 extension makes the backend call a fatal error and end the process, where an error returned to
the caller would do. The Arc Pro B70's driver (compute runtime 26.44.40734.8) does not take that extension, so krn
refuses bfloat16 on the level_zero backend by name before LLVM sees it.

Seen 2026-12-10 by Lane F on loki. `add_bf16.ll` reproduces it.

## State

Not filed. A request to Intel belongs beside it: SPV_KHR_bfloat16 in the compute runtime.
