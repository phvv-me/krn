## [ ] Family template: reductions {#family-reductions .contract}
Refs: ../coverage-program.md, elementwise.md

The template every version of a reduction example follows (#coverage-program, step H4). Folders: L1_047 sum, L1_048
mean, L1_049 max, L1_051 argmax, L1_052 argmin, L1_053 min, each over the middle axis of a (batch, dim1, dim2) input
(reduce dim1, keep batch and dim2), and GM_05, the sum of one long vector. L1_047 already has every competitor, and its
`_triton.py` and `_helion.py` are the models.

### What every version holds
As in [elementwise](elementwise.md): only the algorithm, the devices and number types from `kbench.tensors`, one
`bench(fn)(...)` call, no synchronize; `torch_compile` is derived from `_torch.py`.

### The four competitors
- **`_torch.py`**: the library reduction KernelBench's module calls (`torch.mean(x, dim=1)`, `torch.max(x, dim=1)[0]`,
  `torch.argmax(x, dim=1)`), with the module's `keepdim`.
- **`_triton.py`** (middle axis): L1_047's form. Each program owns one batch row and a tile of dim2 columns, walks
  dim1 in tiles, and accumulates in float32 (sum, mean) or in the input's type (max, min); the columns are contiguous,
  so loads coalesce along dim2. Mean divides once at the end. Argmax and argmin carry a running (value, index) pair per
  column and keep the first index on a tie, as torch does; `tl.argmax`/`tl.argmin` over a tile give the tile's pair.
  int64 offsets.
- **`_triton.py`** (GM_05): two passes, the block partials of the Triton reduction pattern (`tl.sum` over a block per
  program, written to a buffer), then one program summing the partials, so the order is fixed and no atomics make the
  sum depend on scheduling.
- **`_helion.py`**: L1_047's form, `hl.tile` over batch and dim2 with an inner loop over dim1 in tiles and a float32
  accumulator; argmax/argmin as torch ops inside the tile if Helion lowers them, else a running pair, else a named
  refusal with Helion's error.

### Checks
As in [elementwise](elementwise.md): every row `correct` or a named refusal, at small and the timed size, on the lane's
card, with `HOST=<card> /tmp/krn/c1/check_version.sh <lane> <folder> torch,torch_compile,triton,helion bench`; the krn
rows checked and reported. An index result is exact: a version that returns another index on a tie is wrong, not loose.
