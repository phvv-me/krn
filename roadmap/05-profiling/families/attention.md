## [ ] Family template: attention, histogram and transpose {#family-attention .contract}
Refs: ../coverage-program.md, matmul.md, elementwise.md

The template every version of the three remaining whole-kernel examples follows (#coverage-program, step H4): L1_097
scaled dot-product attention, GM_03 histogram and GM_07 transpose. Each has a torch version already; each gets Triton
and Helion.

### What every version holds
As in [elementwise](elementwise.md): only the algorithm, `kbench.tensors` for devices and number types, one
`bench(fn)(...)` call, no synchronize; `torch_compile` derived; provenance in the docstring and in `common.toml`.

### The schedule follows the example
- **L1_097, attention**: the fused forward of Triton's tutorial `06-fused-attention.py` (FlashAttention 2: one program
  per query block and head, an online softmax over key blocks with the running maximum and sum, never the full score
  matrix), at the revision of the installed Triton; Helion's `examples/attention.py` at the installed revision. Products
  at IEEE float32 where the folder is float32 (`input_precision="ieee"`, `dot_precision="ieee"`), never TF32; the
  softmax's exponent in float32. The tutorial's backward pass, its fp8 path and its warp specialization are left out
  unless the folder asks for them. `_torch.py` keeps `F.scaled_dot_product_attention`: say in the provenance which
  backend torch picks for float32 on the card (math or memory-efficient; flash does not take float32).
- **GM_03, histogram**: one program per block of input, a block-local histogram in registers or shared memory
  (`tl.histogram` where it fits the bin count), then one atomic add per bin into the global counts: never one atomic per
  element. Helion: `hl.tile` over the input and `hl.atomic_add` into the counts, or a named refusal with Helion's error
  if it lowers no histogram. Counts are exact integers; any order of the additions gives the same answer.
- **GM_07, transpose**: a tiled copy, each program loading a 2-D tile along the input's rows and storing it along the
  output's rows (`tl.trans` of the tile), tile sizes stated and chosen by a stated sweep rule. Helion: `hl.tile` over both
  axes and `.T` of the tile. Exact.

### Checks before a version counts
Every row `correct` at small and at the timed size on the lane's card:
`HOST=<card> /tmp/krn/c1/check_version.sh <lane> <folder> torch,torch_compile,triton,helion bench`. Attention's
tolerance is the folder's; a Triton or Helion row that misses it is fixed (precision, the softmax's scaling) rather than
the band widened. A version that cannot finish its series in 3 s on the card is reported with its time at mid, never
trimmed.
