# LLVM's AMD backend stops on an arithmetic fence of a uniform float that becomes a half

LLVM 22.1.0 (llvmlite 0.50), level 3. `fence.ll` for `gfx906` and `gfx1030`:

```
error: <unknown>:0:0: in function narrow void (ptr addrspace(1), float): illegal VGPR to SGPR copy
```

The value has to be the same for every lane (here a kernel argument) and has to be rounded to a half after
`llvm.arithmetic.fence.f32`. `llvm.canonicalize.f32` or an empty `asm` in the fence's place compiles, and so does the
fence of a value that differs between lanes. This small kernel compiles for `gfx1201`, where krn's row sums of halves and
its product of a row stopped with the same words.

Found 2026-12-23: krn had put the fence between a float product and its rounding (`llvm-amdgpu-half-product`). It writes
`llvm.canonicalize.f32` now.

## State

Not filed. Next: the same file on the newest LLVM release, then an issue at llvm/llvm-project.
