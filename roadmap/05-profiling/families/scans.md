## [ ] Family template: scans {#family-scans .contract}
Refs: ../coverage-program.md, elementwise.md

### What every version holds
As in [elementwise](elementwise.md): only the algorithm, the devices and number types from `kbench.tensors`, one
`bench(fn)(...)` call, no synchronize; `torch_compile` is derived from `_torch.py`.

### The four competitors
- **`_torch.py`**: the library call KernelBench's module makes (`torch.cumprod`, `torch.cumsum(x.flip(dim)).flip(dim)`,
  the exclusive form as KernelBench writes it, `torch.cumsum(x * mask, dim)`), accumulating in float32 for any narrower
  input (`dtype=torch.float32`), since a scan that rounds each partial to a narrow type drifts on long rows (L1_089's
  torch bfloat16, 2026-11-24).
- **`_triton.py`**: L1_089's row scan. One program per row walks it in blocks sized to the row (at most 1024), scans
  each block with `tl.cumsum` (or `tl.associative_scan` with the operator: a product for cumprod), adds the carry of the
  earlier blocks and carries the block's last value on. Reverse walks the blocks from the end and scans each reversed;

### Checks
As in [elementwise](elementwise.md). A product scan loses digits fastest: if a folder's inputs make cumprod overflow or
underflow, every language meets it alike, and the folder's tolerance, not the version, states what counts.
