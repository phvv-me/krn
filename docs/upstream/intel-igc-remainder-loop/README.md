# Intel's IGC unrolls a loop of 32-bit remainders and its time grows with the cube of the passes

IGC 2.43.9 (compute runtime 26.44.40734.8), `ocloc compile -spirv_input -device bmg` for the Arc Pro B70 on loki. One
kernel holds one counted loop of Euclid steps, `r = x % (y == 0 ? 1 : y)`, over a pair of 32-bit words:

| Passes | Time | Binary |
|---|---|---|
| 16 | 0.14 s | 12,168 bytes |
| 32 | 1.15 s | 19,616 bytes |
| 48 | 3.44 s | 27,168 bytes |
| 64 | 8.47 s | 34,656 bytes |
| 96 | stopped after 25 s | |

The binary grows by the same bytes a pass, so the loop is unrolled whole. The same loop over 64-bit words, which IGC
computes by a call, takes 0.47 s for 96 passes. `steps.ll` is the kernel of 96 passes: write its SPIR-V with LLVM's own
backend (`llc -mtriple=spirv64-unknown-unknown -filetype=obj`), then give it to `ocloc`.

Found 2026-12-23: products of 64-bit fractions (`T.q64`, two 32-bit words) never came back from `zeModuleCreate`, which
no Python signal interrupts. `math.gcd` skips the remainder of a finished pair by a branch now; IGC compiles that loop of
96 passes in 0.2 s.

## State

Not filed. Next: the newest IGC release, then an issue at intel/intel-graphics-compiler.
