## [ ] Family template: losses and pooling {#family-losses-pooling .contract}
Refs: ../coverage-program.md, elementwise.md, reductions.md, norms.md

The template every version of a loss or pooling example follows (#coverage-program, step H4).

### Losses
Folders: L1_094 MSE, L1_095 cross entropy, L1_096 Huber (smooth L1), L1_098 KL divergence (batchmean), L1_099 triplet
margin, L1_100 hinge. Each is an elementwise or per-row term reduced to one number, returned with shape (1,).
- **`_torch.py`**: the module's functional call as it stands (`F.cross_entropy`, `F.smooth_l1_loss`, `F.kl_div`,
  `nn.TripletMarginLoss(margin=1.0)`, the composed MSE and hinge).
- **`_triton.py`**: the term fused into a two-pass global reduction with no atomics (GM_05's form: block partials into
  a buffer, then one program summing them), float32 accumulation, the mean or batchmean division once at the end. Cross
  entropy is a per-row log-sum-exp (L1_024's online maximum and sum) minus the target's logit, then the global mean;
  triplet margin is per-row distances (`||a - p + eps||_2`, as `pairwise_distance` defines it) then the clamp and mean.
- **`_helion.py`**: the same two passes as two kernels (one kernel run on two shapes pays Helion's dispatch on every
  switch, GM_05 and GM_02, 2026-11-24), float32 accumulation.

### Pooling
Folders: L1_041 to L1_043 max pooling 1d to 3d, L1_044 to L1_046 average pooling 1d to 3d, each with the module's
kernel, stride, padding and dilation (max) or count-include-pad default (average).
- **`_torch.py`**: `F.max_poolNd` and `F.avg_poolNd` with the module's arguments.
- **`_triton.py`**: one program per tile of output positions (the innermost output axis contiguous), each looping over
  the window's offsets with the dilation and the padding mask; max pads with -inf, average divides by the full window
  (PyTorch's default `count_include_pad=True`) and, where the folder sets `ceil_mode` or excludes padding, by the count
  PyTorch uses. int64 offsets for the 3-D shapes.
- **`_helion.py`**: `hl.tile` over the output's batch, channel and inner positions with the window loop inside.

### What every version holds and the checks
As in [elementwise](elementwise.md): only the algorithm, the devices and number types from `kbench.tensors`, one
`bench(fn)(...)` call, no synchronize; `torch_compile` derived; every row `correct` or a named refusal on the lane's
card; krn rows checked and reported.
