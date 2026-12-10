# LLVM 22.1's SPIR-V backend writes invalid binaries for later modules of one process

llvmlite 0.50.0 (LLVM 22.1.0), triple `spirv64v1.5-unknown-unknown`, codegen level 0. Emitting the same module
several times in one process gives a valid binary the first 2 to 4 times; after that `spirv-val` reports "Id 2 is
defined more than once". Intel's compute runtime then stops on the invalid binary (see
[intel-igc-invalid-spirv-segv](../intel-igc-invalid-spirv-segv/)), which is how it first looked like a driver crash.

Seen 2026-12-10 by Lane F on loki (Arc Pro B70), read from the lane's hand-in; the independent review reruns it.

## Reproduce

`state.py t_sqrt.ll none out-` with the environment's interpreter writes `out-0.spv` to `out-7.spv`; from
`out-3.spv` on the binaries are invalid (`spirv-val`). Setting `-spirv-ext` once or before each emission (`once`,
`each`) does not change it.

## What krn does

The level_zero backend writes each module's SPIR-V in a child process of its own (`56a03c52`), about 0.06 s a
module. Not yet checked: whether the CPU place's JIT or the AMD backend's in-process llvmlite path keep state
across modules in the same way.

## State

Not filed. Next: a reproduction on LLVM trunk without llvmlite, then an issue at llvm/llvm-project.
