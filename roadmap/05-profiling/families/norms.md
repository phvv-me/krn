## [ ] Family template: norms {#family-norms .contract}
Refs: ../coverage-program.md, elementwise.md, reductions.md

The template every version of a normalization example follows (#coverage-program, step H4). L1_023 softmax and L1_040
layernorm have every competitor; their `_triton.py`, `_triton_autotune.py` and `_helion.py` are the models. To write:
L1_024 log softmax (rows of 393216), L1_033 batch norm (training statistics per channel over batch and plane), L1_034
instance norm (per sample and channel over the plane), L1_035 group norm (8 groups), L1_036 RMS norm (over the channel
axis, at every pixel), L1_037 Frobenius normalization (one norm of the whole tensor), L1_038 L1 and L1_039 L2
normalization (rows of 65535).

### What every version holds
As in [elementwise](elementwise.md): only the algorithm, the devices and number types from `kbench.tensors`, one
`bench(fn)(...)` call, no synchronize; `torch_compile` is derived from `_torch.py`.

### The schedule follows the shape
Each example is a statistic over some axes, then an elementwise apply. Which schedule wins depends on how many
independent statistics there are against how long each is:
- **Many short statistics** (RMS norm: one per pixel over 64 channels; L1, L2 over rows of 65535 at batch 4096): one
  program per statistic, or a tile of several, holding the values in registers where they fit (L1_023 `_triton.py`'s
  short-row path), so each value is read once.
- **Few long statistics** (batch norm: 64 channels each over 64 x 512 x 512 values; instance and group norm at batch
  28; Frobenius: one statistic over everything): split each statistic into chunks across programs, a first kernel of
  chunk partials (sum and sum of squares shifted by the statistic's first value, so the variance keeps its digits), a
  second that joins them and applies, walking the chunks in reverse to reuse L2 (L1_040 `_triton.py`'s split path).
  Frobenius is the extreme case: one global sum of squares, then the scale, with no atomics, so the order is fixed.
- Strided axes (batch norm's channel is the second axis of NCHW; RMS norm reduces over it at every pixel): load along
  the contiguous axis and accumulate along the strided one, as L1_047's middle-axis reduction does.

### The four competitors
- **`_torch.py`**: the functional call KernelBench's module makes (`F.batch_norm(..., training=True)`,
  `F.group_norm(x, 8)`, `torch.log_softmax`, the composed RMS, L1, L2 and Frobenius forms as the module writes them).
- **`_triton.py`** and **`_helion.py`**: the schedule above, float32 statistics, int64 offsets; Helion through
  `hl.tile` over the independent axes with an inner loop (or the split into two kernels) as L1_040's `_helion.py` does.

### Checks
As in [elementwise](elementwise.md).
