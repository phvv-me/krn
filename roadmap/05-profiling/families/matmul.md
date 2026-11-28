## [ ] Family template: matmul {#family-matmul .contract}
Refs: ../coverage-program.md, elementwise.md

The template every version of a matrix product example follows (#coverage-program, step H4). L1_001 square matmul and
L1_016 transposed A have every competitor; their `_triton.py` (Triton tutorial 03 with grouped program ids) and
`_helion.py` (`torch.addmm` on tiles) are the models. To write: L1_002 standard, L1_003 batched, L1_004 matrix-vector,
L1_005 matrix times scalar, L1_006 large K, L1_007 small K, L1_008 irregular shapes, L1_009 tall-skinny, L1_010 and
L1_011 tensor-matrix (3-D, 4-D), L1_012 diagonal times matrix, L1_013 symmetric, L1_014 and L1_015 triangular results,
M1 float64, S3 2:4 structured sparse.

### Precision is part of the contract
float32 products run at IEEE float32: `tl.dot(..., input_precision="ieee")` in Triton, Helion's `torch.addmm` with
`torch.backends.cuda.matmul.allow_tf32` left off (PyTorch's default), FMA contraction off where the folder's tolerance
needs it. TF32 is a different, cheaper product and never stands in for float32. M1 is float64 throughout: Triton's
`tl.dot` on float64 where the card runs it, else a named refusal naming the missing float64 dot.

### The schedule follows the shape
- **Square and standard** (002, 013, 014, 015): L1_001's tiled GEMM with grouped ordering for L2. 014 and 015 skip the
  output tiles entirely below (or above) the diagonal and write zeros there, as an expert would, rather than computing
  then masking.
- **Batched and tensor-matrix** (003, 010, 011): the batch as the grid's third axis, or folded into M when the right
  operand is shared (010, 011: `(b*i*j, l) @ (l, k)`), so one GEMM covers it.
- **Skinny and odd** (004 matrix-vector, 006 large K, 007 small K, 008 irregular, 009 tall-skinny): 004 is a
  bandwidth-bound row reduction (one program per tile of rows, a dot over K), not a GEMM; 006 splits K across programs
  with a second reduction pass (split-K), since few output tiles cannot fill the card; 007 uses a single K step; 008 and
  009 pick tiles to the shape.
- **Elementwise in disguise** (005 matrix times scalar, 012 diagonal times matrix): the elementwise template, not a GEMM.
- **S3, 2:4 sparse**: Triton exposes no sparse tensor-core dot and Helion lowers none: both are named refusals that say
  so, unless the installed Triton documents a semi-structured dot.

### What every version holds and the checks
As in [elementwise](elementwise.md): only the algorithm, `kbench.tensors` for devices and number types, one
`bench(fn)(...)` call, no synchronize; `torch_compile` derived; every row `correct` or a named refusal on the lane's
card; krn rows checked and reported.
