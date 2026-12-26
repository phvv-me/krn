# Intel's IGC crashes on an invalid SPIR-V binary instead of rejecting it

IGC 2.43.9, compute runtime 26.44.40734.8, Level Zero driver 1.3.40734, Arc Pro B70 (xe2_hpg) on loki. Given an
invalid binary (`ceil.spv` or `cbrt.spv`, in which an id is defined twice: the product of
[llvm-spirv-state-across-modules](../llvm-spirv-state-across-modules/)), the first `zeModuleCreate` fails with "IGC:
Internal Compiler Error: Segmentation violation" and a second build in the same process ends in SIGSEGV. A hang of
500 s in `test_tensor_copy` earlier the same day was most likely the same input.

Seen 2026-12-10 by Lane F; it reproduces with bare Level Zero through ctypes (the lane's `zeloop.py`, on loki, not
kept here).

## State

Not filed. Next: the bare Level Zero loop as a file in this folder, then an issue at intel/intel-graphics-compiler.
