## [ ] Every example against four competitors {#coverage-program}
Depends: #bench-warm, #short-forms
Refs: bench-examples.md, bench-languages.md, ../20-foundation-kernels/winning-patterns.md

### Where it starts, 2026-11-24
169 example folders, each with a krn version. 34 have four or more competitor versions, mostly library calls (numpy 155, torch 135, CuPy 37, JAX 35, MLX 33); written-kernel competitors (Triton, Helion, CuTe and the rest) exist in 8. 13 folders have none. The four fixed competitors need about 520 new versions, about 160 of them written Triton.

### The rule of the four
Every example gets `_torch.py`, `torch_compile` (derived, below), `_triton.py` and `_helion.py`, each the best its language does, citing the reference it follows. Where a language cannot express an example (a cluster's distributed shared memory in Triton, a rounding mode torch does not expose), the version raises a named refusal that says what the language lacks, and that row counts as the competitor's answer; a contrived version that measures something else never does. Existing extra languages stay. krn keeps one or two versions (`_krn.py`, `_krn_library.py`; #short-forms).

### H. The harness first
1. **H1, derived versions** (built 2026-11-24). `torch_compile` is the torch version with its benched callable compiled (`mode="max-autotune-no-cudagraphs"`, `dynamic=False`): kbench derives it from `_torch.py`, so no file repeats it and its tokens are torch's plus the compile. The eight `_torch_compile.py` files go.
2. **H2, the number types in one place** (built 2026-11-24: `kbench.tensors`; the five multi-type examples and the 128 `_best_device` copies moved onto it; the Triton fp4 helpers still repeat in-kernel). The device placement and the bf16, fp8 and fp4 codecs every torch-based version repeats (a 60-line `Codec` in each torch file, the `NUMPY`/`_device`/`_numpy` plumbing in each Triton file) move into kbench, so a version holds only its algorithm and the token counts compare algorithms, as krn's own `tensor()` already allows.

### F. The families, in this order
| Family | Folders | Note |
|---|---|---|
| elementwise | ~46: E1, E2, L1 activations, mingpt gelu, GM vector add, grayscale | mechanical; Triton and Helion through libdevice |
| reductions | 7 | |
| scans | 7 | |
| norms | 10 | split rows where rows are few and long |
| losses | 6 | |
| pooling | 6 | |
| matmul | 16 | tensor cores; krn trails cuBLAS in every cell today |
| convolution | ~37 | implicit GEMM in Triton and Helion |
| attention | 1 | flash attention as the Triton reference |
| krn's feature series | ~30: A, C, F, G, GM, H, M, N, P, R, S, U | many need named refusals |

### Progress, 2026-11-24
All 169 folders have torch, Triton and Helion (torch.compile derived), against 8 in the morning of 2026-11-24: elementwise (42), reductions (6 new), scans (6), norms (8), losses and pooling (12), matmul (16), convolution (36: depthwise and pointwise 9, dense 10, transposed 17), attention, histogram and transpose (3), and the krn feature series (32: numerics 19, mechanisms 13, by [features](families/features.md), where a competitor uses its own form of the folder's mechanism where it has one and its plain idiom otherwise, and says which). Each batch was rerun on a card other than or beside the agent's and reviewed by a Haiku critic (the numerics review is the last open); every row is `correct` apart from torch's own accuracy failures and the compile and run limits below, and no competitor is refused where its language can compute the output.

### Mac languages: MLX, Mojo and Julia (opened 2026-11-25)
Owner, 2026-11-25: "For Mac, we must add MLX and mojo and Julia for all examples!" On the Mac the competitors were torch
(MPS) and torch.compile alone, since Triton and Helion need CUDA. The rule of the four holds: each version is the best
its language does, or a named refusal that says what the language lacks.
- MLX is a library language. A version calls MLX's operations only, never `mx.fast.metal_kernel` (that takes Metal
  Shading Language, which we never write), and queues its work with `mx.async_eval`; kbench waits on MLX's own stream
  (the `MLX` clock, `Host.mlx_synchronize`), as it waits on torch's MPS queue. Before that, kbench had no MLX wait and
  each version blocked in `mx.eval`, so every MLX row timed a synchronize (118 to 128 us a call on softmax and gelu,

### C. The compiler after the harness
W3 (argument facts in the specialization key, vector access as a pass) and W5 (reductions and scans compiled to the split form), measured on the short forms (#short-forms) and on the families as they land.
