# LLVM 22.1.0, x86: the sign bit of a `bfloat` loaded from memory stops the back end

Not filed: LLVM 23.1.0 and trunk compile `repro.ll` (checked 2026-11-18 with llc 23.1.0 and the assertions build of
trunk), and the skill's rule is that a bug a newer release has fixed is not filed. llvmlite 0.50.0, the newest release,
bundles LLVM 22.1.0, so krn meets it until llvmlite moves.

- `repro.ll`: load a `bfloat`, take its bits, keep the sign bit, store the word. `llc` 22.1.0 with assertions stops at
  `SelectionDAG.cpp:7844`, "Shift operators return type must be the same as their first arg", under
  `TargetLowering::SimplifyDemandedBits` from `DAGCombiner::visitAND`: the fold that turns a mask of the sign bit of a
  float's bits into FGETSIGN makes the i32 node and shifts it as an i16. The fold leaves out `half` and `fp128` and
  not `bfloat`.
- `control.ll`: the same module with `half`, which compiles.
- `module.ll`: the module of 3,300 lines where it was first reproduced (`multigammaln` of a `bf16`).
- What also stops: the mask written as 2 shifts, or as a select on `icmp slt`. What compiles: the same mask on a
  `bfloat` argument, on an `i16` load, the mask of the size bits, and the sign taken as the word less its size bits
  (`xor (and x, 32767), x`), which is the form krn's host printer writes (`sign_bit_by_difference`).
