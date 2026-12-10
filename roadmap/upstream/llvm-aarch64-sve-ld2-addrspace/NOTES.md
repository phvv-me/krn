# LLVM 22.1.0, AArch64 SVE: an interleaved load from addrspace(1) aborts code generation

Not filed: LLVM already has it as llvm/llvm-project#183265, closed by #189992 ("Remove addrspace(0) restriction from
all SVE/SME memory intrinsics", merged 2026-04-09, after the 22.x branch). llvmlite 0.50.0, the newest release
(2026-09-29), bundles LLVM 22.1.0, so krn meets it until llvmlite moves to LLVM 23.

- `repro.ll`: a `<vscale x 8 x i32>` load from `ptr addrspace(1)` split by `llvm.vector.deinterleave2`, with `+sve`.
  The interleaved-access pass lowers the pair to `llvm.aarch64.sve.ld2.sret`, whose pointer parameter is `ptr` in
  address space 0, and LLVM's assertions build stops at `Instructions.cpp:757`, "Calling a function with a bad
  signature!" (`repro.out.txt`, `repro.out2.txt`: two runs, llvmlite 0.50.0 on gold's GB10, 2026-12-06).
- `control.ll`: the same module in address space 0, which compiles to one `ld2` (`control.out.txt`).
- `run.py`: generates code for a module with llvmlite alone, for `aarch64-unknown-linux-gnu`.
- Where krn met it: the CPU integration suite on gold aborted at `test_math_classes.py`'s complex class kernel, where
  the loop vectorizer reads the c64 array as pairs with scalable vectors at level 3. The host printers name NVVM's
  address spaces, so every kernel pointer is `ptr addrspace(1)`. Grace's SVE takes the same path for any stride-2 load.
- Workaround: `tests/hardware/cpu-flat-pointers.diff`, the CPU JIT compiles every module in address space 0. Drop it
  once llvmlite ships LLVM 23.
