# torch.compile's cumsum under max-autotune: a split-scan workspace overrun

Board 9's `GM_02_prefix_sum` row for torch.compile erred by 3.78e4 at n = 100,000 on the whole GH200 (job 4391684).
kbench compiles with `mode="max-autotune-no-cudagraphs", dynamic=False` (`kbench.derive.torch_compile`), which turns
on Inductor's coordinate-descent tuning.

`hunt.py` runs fresh processes on a quarter GH200 (torch 2.15.0+cu132, Triton 3.9.0, driver 615.71.09) and logs each
one's error and the configuration Inductor kept for the scan kernel. In job 4393417, 9 of 20 processes summed wrong
(1.4e4 to 3.9e4); with an empty cache every wrong one had kept `R0_BLOCK` 64 or 128, every right one 256 or 512.
The lake keeps the output, `krn/krn.py/evidence/bench/checks-1205/gh200-cumsum-hunt/hunt.txt`.

Inductor sizes the split scan's workspace for `ceil(n / min_split_scan_rblock)` blocks a row (256 by default,
`codegen/triton_split_scan.py`), and the starting configurations respect that floor
(`heuristics/triton_codegen/reduction.py`), but the coordinate-descent tuner bounds `R0_BLOCK` only by
`inductor_meta["min_rblock"]`, which the split-scan kernel did not set. A smaller block launches more programs than the
workspace holds, so the look-back reads and writes past it.

Known upstream: [pytorch/pytorch#197493](https://github.com/pytorch/pytorch/issues/197493), closed 2026-11-25 by commit
`a9f74da989` on main (`self.min_rblock = config.triton.min_split_scan_rblock` in `TritonSplitScanKernel`). torch
2.15.0 (2026-10-28) does not hold it, so nothing is filed: check the row again on the release after 2.15.0. Until then
a wrong torch.compile row in a folder that scans is this bug. The overrun can write into neighboring allocations;
kbench's input fingerprint sees one in a shared draw only where it touches a sampled element.

The first two reproductions were wrong turns worth remembering: one used Inductor's default mode (no coordinate
descent), and one compared a cold with a warm cache, which only looked causal because the tuner's choice varies from
process to process. The tracker search missed #197493 because its title says "split-scan workspace" and
"R0_BLOCK"; searching the mechanism ("coordinate descent", "workspace overrun") rather than the symptom finds it.
