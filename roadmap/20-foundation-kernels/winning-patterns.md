## [ ] Winning patterns: simple, repeatable schedules {#winning-patterns}
Depends: #schedule-launch #launch-argument-block
Refs: ../05-profiling/autotuning.md, ../05-profiling/bench-languages.md, ../03-compiler/specialization-contracts.md, ../17-tuning/tuning-from-first-principles.md
Gate: On every rung of a two-axis ladder (row count by row length) at `f32`, `bf16`, `f8e4m3fn` and `f4e2m1fn`, the short krn body of each problem ([#short-forms](#short-forms)) is fastest or within the noise of the fastest language on the RTX 4090. That holds for gelu, cumsum, layernorm and softmax, each short body then replacing the scheduled `_krn.py` it compiles to, and every schedule choice is shown by `explain()`.

**From the owner, 2026-11-22.** "How can we study the winning patterns and use them to make simple, repeatable solutions with minimal code? What from triton and helion should we bring to krn?" The day before: "it is time we stop just analyzing static numbers but scaling laws, showing krn can beat others in all other alternatives at several input sizes and dtypes."

**Why now.** On the board of 2026-11-22 krn is fastest in 8 of 12 cells, but only by hand schedules. The `_krn_fast.py` versions cost 2.2 to 2.7 times the tokens of the plain ones, and the plain ones are 2 to 550 times slower. Every best version reaches the card's bandwidth at the large size, so single numbers no longer separate the languages.

### The method: how a pattern is studied {#pattern-method .contract}
1. **Find.** On the ladder, the cells where another language beats krn, and those where krn beats them all.
2. **Explain.**
   - Split host time from GPU time (`--bench-profile`).
   - Compare the achieved rate with the card's roof.
   - Read the counters of the two kernels: DRAM bytes, L2 hit rate, issue slots, registers.
   - Diff their code: vector width, instruction mix, grid shape and order.
3. **Isolate.** A/B the one change in variant files, in the same session and clock, flushed, with the same check. Examples are rev, ev_store and ev_both, and 64, 128 and 256 chunks, on 2026-11-22.
4. **Promote.**
   - A pattern that wins in at least two problems or two types becomes a compiler rule, always on, or a schedule dimension, searched, with a default.
   - The example's hand form of it is then deleted.
   - A pattern that wins once stays a note.
5. **Record.** A row of the catalog below, the A/B table in the lake, and the finding in AIZK.

### Catalog, 2026-11-22 {#pattern-catalog}
| | Pattern | Seen in | Effect measured | Where it belongs |
|---|---|---|---|---|
| P1 | Cut a long row into chunks, one block each, then combine the partials | krn `_krn_fast` layernorm and softmax; Triton's layernorm, which copied it | Triton fp4 2.09 to 0.245 ms | W5 |
| P2 | The second pass takes the chunks in reverse, reading what the first left in L2 | Triton A/B; krn layernorm | Triton 3 to 12%; krn fp4 264 to 226 µs, fp8 237 to 172 µs (unflushed) | W5, a grid-order dimension |
| P3 | Enough chunks to fill the card | Triton A/B, rows of 4M | 256 a row beat 128 by 0.4 to 2.4% and 64 by up to 11% | W4, a searched dimension |
| P4 | 16 bytes a lane in one vector load and store | krn's wide tile store; Triton | gelu fp4 at the speed of a krn copy | W3, an IR pass specialized on alignment |
| P5 | No masks when the sizes divide evenly | Triton layernorm (`EVEN`) | not isolated | W3, a derived constant |
| P6 | Several elements a lane before one block collective | krn cumsum, 4 a lane | bf16 7.13 to 4.73 ms | W5 |
| P7 | fp4 rounding by compares on the float pipe, or a binary search of the midpoints | Triton gelu; krn's encode | Triton −9.5%; krn 35 to 18 µs a layernorm | built, `narrow_floats.py` |
| P8 | A table of every code for a function of one narrow value | krn gelu fp4 and fp8 | as fast as a krn copy | W6, extended to chains |
| P9 | Launch arguments packed once, one match a repeated call | krn | 10.3 to 7 µs a call | W2 |
| P10 | Eviction hints on loads and stores | Triton A/B | no gain, or 2 to 5% slower | rejected |
| P11 | An arithmetic fp4 codec in torch | torch, torch.compile | eager 3 to 5 times slower, compile unchanged | rejected |

### What to bring from Triton and Helion {#pattern-borrow .contract}
**From Triton.**
- **Specialization on argument facts.** Pointer alignment to 16 bytes, integer divisibility by 16, and a value of 1 enter the key, so vector access needs no run-time check or scalar fallback.
- **Derived constants.** Like `triton.heuristics`, an even split is computed from the arguments and specializes the kernel without masks.
- **Masked edges.** A load or store at a tile edge is masked, with a fill value, and needs no failure state.
- **Searched configurations.** `autotune(configs, key)` keeps a cache per key, with pruning before timing.
- **Program-order remaps.** Grouped ordering for L2 and persistent loops.
- **Pipelined loads.** Staged loads in loops (`num_stages`) for the products.

**From Helion.**
- **Schedules are configuration, not code.** The body names tiles of the iteration space. Block sizes, a reduction in one block or as a loop, the indexing style, the program-id mapping and L2 grouping are dimensions of a configuration.
- **Search offline, pin the result.** The search ends by printing a configuration to pin, so a production kernel names its schedule (`config=`).

**Not brought.**
- Pointer arithmetic in user code: krn keeps typed tensors and slices.
- A search of minutes at the first call by default: krn reuses measured tables and never explores during an ordinary launch (#schedule-levels).
- Compiling through Triton ([route.md](../route.md) defers it).

**What krn adds.**
- Split reductions and scans derived from the body. Neither tool automates them, and Helion's search did not find the split layernorm (1.43 to 1.50 ms at fp4, against 0.245 for the split Triton kernel).
- Tables for the narrow types.
- Number-type parameters (`acc: type[A]`).

### [ ] W0. The scaling ladder in two axes {#pattern-ladder}
**Do.**
- Extend kbench's ladder (`--bench-ladder`, `scaling.py`), which climbs only the batch axis, to a grid of row count by row length, spanning 2^14 to 2^30 elements at each of the four types.
- Fit, per language, the floor, the asymptotic rate and the half-rate work.
- Plot time against bytes, one curve a language.

**Needs.** kbench `common.ladder`, the `[check]` table's batch axis, and the type axis (`[types]`).

**Deliver.**
- The ladder option and a `[ladder]` table in each `common.toml` naming the second axis.
- Curves for gelu, cumsum, layernorm and softmax on the RTX 4090, then the RTX 5080 and the Apple GPU.
- The table in the lake.

**Check.**
- Every language at its best version climbs every rung, or is marked out of memory.
- The crossover sizes are listed per problem and type.

### [ ] W1. The pattern catalog {#pattern-study}
**Do.** Apply #pattern-method to every cell of W0 that krn does not win, and fill #pattern-catalog.

**Needs.** W0, `--bench-profile`, Nsight Compute on pedro-cvlab, and the A/B variant layout of 2026-11-22.

**Deliver.** Catalog rows, each A/B table in the lake, and each finding in AIZK.

**Check.** Every promoted pattern names its two problems or types and the task that turns it into a rule or a dimension.

### [ ] W2. One launch plan a signature {#pattern-launch-plan}
**Do.**
- Fold `Kernel.recent`, the launcher's repeats (`_internals/launch/repeat.py`) and `CoreKernel`'s configuration and packed arguments into one plan object, built at the first call of a signature.
- The plan checks the identity of the tensors and one settings stamp, then calls the native launch.

**Needs.** #launch-argument-block, `frontend/kernel.py`, `runtime/launcher.py`, `_internals/cuda/core_kernel.py`.

**Deliver.** The plan, fewer lines in those three modules, and example 843 unchanged.

**Check.**
- 3 µs of host time a repeated call on the RTX 4090; 7.1 today.
- Under 15 µs on the M4 Pro.
- Every way a call can differ (example 843) still re-plans.

### [ ] W3. Specialization on facts, vectors as a pass {#pattern-facts}
**Do.**
- Alignment and divisibility of each tensor and integer argument, and derived constants such as an even split, enter the specialization key (#specialization-contracts).
- Vector access moves from the printer's pattern in `_internals/nvvm/tiles.py` to an IR pass. The pass runs after the code is simplified, so a named tile and a reduction's loads get 16-byte access too.

**Needs.** The wide store of 2026-11-21, `compiler/` capture and lowering, and the printer.

**Deliver.**
- The pass.
- The run-time alignment checks and scalar fallback of aligned launches removed.
- The stats passes of layernorm and softmax reading 16 bytes a lane.

**Check.**
- gelu written with a named tile runs as fast as the inline form.
- Layernorm fp8's stats pass drops from 48 µs toward the bytes-moved bound.
- Narrow and launch tests pass on every device.

### [ ] W4. Schedule search over launch-configuration candidates {#pattern-search}
**Do.**
- Constants are not tunable (owner, 2026-11-26), so no `Const` parameter declares candidates: the candidates are launch configuration (tiles, blocks, the chunk count). `tune="search"` times them once per device, shape class and type, inside a budget, and writes level 4 of #schedule-levels.
- `explain()` names the winner and can print it as a pinned value.

**Needs.** #autotuning (#tune-mode, #tune-report), and W0's ladder for the shape classes.

**Deliver.** The search, the cache, and the hand constants of the benchmark kernels (`TILE`, `LANES`, `BLOCKS`, `ROWS`, the chunk count) replaced by candidates.

**Check.**
- The searched schedule matches or beats the hand constants on every W0 rung.
- A second process reuses the cache without timing.

### [ ] N. `normalize`: one function for every normalization {#pattern-normalize .contract}
**From the owner, 2026-11-22.** "Instead of doing just layer norm, could we have a general normalization function that accepts several sorts of metrics and distance functions and works in a more generalized way? And then we can create, of course, a few specializations that optimize for certain kinds of distances, maybe, or certain kinds of shapes."

**The form.** Over `axis`, `y = then((by(x) - center) / scale)`, optionally times `weight` plus `bias`. `center` and `scale` are statistics of `by(x)` along the axis, and the scale is a distance from the center. Ten problems of `examples/kernelbench` are this one function with different arguments:
- L1_023 softmax and L1_024 log softmax;
- L1_033 batch, L1_034 instance and L1_035 group norm;
- L1_036 RMS, L1_037 Frobenius, L1_038 L1 and L1_039 L2 norm;
- L1_040 layer norm.

The `soften` of example 293 is its softmax family (`by` and `then`), so it folds in here.

**Then, 2026-11-22.** "What if I wanted to use the function mean or the function RMS? I think you have to generalize this more ... you can just put everything inside math. It's fine. krn.math." So the center and the scale are plain reductions of `krn.math`, `f(x, axis=-1, keepdims=False)` with NumPy's names, and a parameter that receives a kernel needs no annotation.

```python
# Built 2026-11-22: krn.math reductions (mean, var, std, rms, mean_abs, amax, amin, ptp, logsumexp, softmax,
# log_softmax); krn.la (owner: "create krn.la for linear algebra like normalize and norm") with norm, normalize,
# softmax and log_softmax, their schedules in krn.la.lines (functions, tile, chunks, partials, forms).
from functools import partial
from krn import math
from krn.la import log_softmax, norm, normalize, softmax

layer = normalize(x, 3, center=math.mean, scale=partial(math.rms, eps=1e-5))
rms = normalize(x, scale=partial(math.rms, eps=1e-6))
unit = normalize(x, scale=norm)  # partial(norm, ord=1) and ord=math.inf likewise; math.mean_abs
minmax = normalize(x, center=math.amin, scale=math.ptp)
instance = normalize(x, 2, center=math.mean, scale=partial(math.rms, eps=1e-5))  # N, C, H, W
group = normalize(x.reshape(n * groups, -1), center=math.mean, scale=partial(math.rms, eps=1e-5))
weights, logs = softmax(x), log_softmax(x)
```

A line of at most 8192 values runs the two functions as written in a register tile, so any reduction runs there, a user's kernel too. A longer line takes the listed reductions, each mapped to its chunk form (`CENTERS`, `SCALES`), and refuses another by name.

**A statistic is a monoid over the axis.** It has an identity state, a lift of one value, an associative combine and a finish from the state and the count. A scale statistic may read the center.
- **Distances.** A user's distance is `stat.distance(d, finish=...)`: the mean of `d(v - center)` over the axis, then `finish`. Lp, Huber or log-cosh is one line.
- **One pass or two.** The combine is what the split schedules of W5 run: chunk partials, a combine across chunks, then the apply pass. The statistic declares whether its center and scale share one combinable state, so that both come from a single read.
  - One pass: mean with std (count, shifted sum, shifted squares); min with range; RMS; the online maximum with the sum of exponentials for `by=exp`; the L-infinity distance from the mean (from max and min).
  - A second read: a scale that needs the finished center, such as the mean absolute deviation.
  - Selection, not a monoid: a median center.

**Specializations, chosen by value dispatch on the arguments and by the key (W3, W4):**
1. **By the statistic's algebra:** one pass, a second read, or selection, as above.
2. **By `by`:** `exp` takes the max-shifted stable form, and a narrow input reads `by` from a table (W6).
3. **By shape:**
   - Many short rows: one row a warp, held in registers, so each value is read once and written once. This is a hypothesis to measure: the board's versions all read twice.
   - Medium rows: one block a row, the second read from L1 or shared memory.
   - Few long rows: chunk partials across blocks, the apply pass reversed for L2 (P1 to P3).
4. **By type:** the accumulator type parameter (`acc`), 16-byte access (W3), and the narrow output's encode.
5. **Affine:** `weight` and `bias` fused into the apply pass.

**Names.** `softmax`, `log_softmax`, `layer_norm` and `rms_norm` stay as names of the specializations, as the owner asked on 2026-11-21 for softmax. `group_norm`, `instance_norm` and `batch_norm` of `lib/norms.py` become calls of `normalize` (Proposed: the block templates `rms`, `l1`, `l2` and `frobenius` become the statistics).

**Do.**
- Build `normalize` and the statistics in `krn.lib`, with the specializations above, on the schedules of W5.
- Rewrite the `_krn_library.py` of the ten folders as one call each. Their `_krn.py` stay written kernels, the short bodies W5 compiles.
- Rewrite example 293 on `normalize`.

**Needs.** W3, W4, W5, W6; `lib/norms.py`, `lib/tensor_scan.py` (the row softmax kernels), example 293.

**Deliver.** The function, the statistics, the ten folders at the four types, the example, and README.

**Check.**
- On the W0 ladder at the four types, each of the ten problems is fastest or within the noise of the fastest language.
- Each specialization is named by `explain()`.
- A user statistic (Huber) runs on every device against NumPy in float64.

### Strategies and measured defaults {#pattern-decide .contract}
**From the owner, 2026-11-22.** "The problem with bucketing is that we are forcing some tuning parameters. ... A sum on an axis: very small, per thread; intermediate, warp cooperation; very large, a block and a prefix sum. But this depends also on the other axis of the tensor: billions of small vectors, a few large vectors, or thousands of large vectors." The approaches can be predefined. Whether their boundaries can be preselected for each size and type is the open question, and the scaling-law analysis answers it. "When I mention optimization, it is not that the default version has to be the fastest, but that it is possible just by changing a few arguments to get the fastest version for a specific data type or scenario." Also a generalized default argument: per data type or device, a table of the arguments to use as default.

**The contract.**
1. **The strategies are predefined.** Each line operation (normalize, reduce, scan, map) has a closed set of them, each a kernel body over the statistic structs:
   - one line a thread;
   - one line a warp;
   - several lines a block in a register tile;
   - one line a block, looped;
   - one line across blocks, as chunks.

   Each strategy takes its own `Const` parameters (lines a block, lanes, chunk count, write order).
2. **The schedule is an argument.** `normalize(x, ..., schedule=AUTO)` takes a strategy struct with its parameters; any call may pin one (level 1 of #schedule-levels).
3. **AUTO reads a measured table.** For each operation, device architecture and number type, the table maps the plane of (lines, line length) to the strategy and parameters that won there on the W0 grid. A call takes the region its shape falls in, read on logarithmic axes. The table is level 4 when measured on the machine and level 5 when shipped; the heuristic of level 6 covers a device with no row.
4. **The boundaries come from the grid, never from a guess.** A region's edge is where the winning strategy changes on the grid. Between cells the edge is where the scaling fits of the two strategies cross: floor plus work over rate, each read from the grid.
5. **`explain()` names the strategy and the row of the table that chose it.**

**Kernels as data classes.** A chunk form is a `@struct` whose method is its kernel and whose `Const` fields are its parameters (`Rms(eps=...)`, `Norm(ord=...)`), built from the partial of the `krn.math` reduction it stands for. A kernel calls the methods of a struct passed in, specialized by the struct's class. A strategy is a struct of the same kind, so a schedule fits the five arguments of a kernel and changes nothing else.

### [ ] G. The generalized leaderboard {#pattern-leaderboard}
**Do.**
- Rewrite each family of `tests/bench` (the leaderboard, `examples/kernelbench` until 2026-11-27) on its generalized
  function:
  - **normalize:** L1_023, L1_024, L1_033 to L1_040;
  - **reduce:** L1_047 to L1_053;
  - **scan:** L1_089 to L1_093;
  - **map:** the activations.
- The leaderboard ranks these versions; the hand-scheduled ones stay only until W5 replaces them.
- On 4 problems run optimization rounds, each followed by an independent critic: L1_040 layernorm, L1_023 softmax, L1_047 the sum over a dimension, L1_089 cumsum. The rounds optimize time, peak memory and flexibility, and the target is that the fastest version for any cell is reachable by arguments.

**Needs.** N, #pattern-decide, W0's grid, kbench's grid report.

**Deliver.** The rewritten folders, the measured tables of the 4 problems, and a critic report a round.

**Check.** On the grid of each of the 4, the best argument choice is fastest or within the noise of the fastest language in every cell, and AUTO is within 10 percent of that choice.

### [~] W5. Reduction and scan schedules derived from the short body {#pattern-split}
**State, 2026-11-26.** Built in the IL copy as the chunks pass: a declared reduction, scan or one-pass pair over a long
axis splits into phases separated by a device barrier, each phase a launch sharing workspaces (cooperative launch not
yet). A rows loop is planned by the row's size class (a thread, a group, a block per row, or chunks). The chunk count
comes from `Target.resident_blocks` and the row count's power-of-two bucket. The examples went back to their short
bodies (the hand splits are kept as the speed reference in `/tmp/krn/il/hand-split/`). Round 4 showed the family
kernels at batch 1 still on one thread, because the row count was built inside the loop; the fix lands in window 4,
and round 5 measures against the hand versions.

**Do.**
- A reduction, scan or normalization over a long axis with few rows compiles to chunk partials and a combine. Two launches are ordered for L2 (P1, P2); one cooperative launch is used where the grid fits.
- Several elements a lane come before one block collective (P6).
- The choice between one row a block and split rows is part of the key (W3), searched by W4.

**Needs.** C2 of slot 1 (declared reductions and scans), W3, W4.

**Deliver.**
- The schedules.
- The `_krn_fast.py` of layernorm, softmax and cumsum deleted.
- Their `_krn.py` unchanged or shorter.

**Check.** The plain bodies match the `_krn_fast` numbers of 2026-11-22 on the timed size (layernorm fp4 0.232 ms, cumsum bf16 4.709 ms) and hold on every W0 rung.

### [ ] W6. Narrow-type tables generalized {#pattern-tables}
**Do.**
- A pure elementwise expression of one input of 8 bits or fewer, whatever its length, is folded at compile time into one table of its result, rounded once.
- fp4 decodes by a byte permute of a 16-entry register table.
- An expression of two fp4 operands reads a 256-entry table.
- fp8 pairs and every accumulation convert to `f32`, as the reduction contract says.

**Needs.** `has_table` in `compiler/capture.py` and the 256-byte tables of the 62 functions (2026-11-18), and `narrow_floats.py`.

**Deliver.** The folding rule, the permute decode and the fp4 pair tables.

**Check.**
- `gelu(x) * 0.5 + 1` on fp8 runs as fast as a copy.
- The fp4 layernorm's decode cost (8 µs) drops.
- Every code, and every pair of fp4 codes, matches the f64 reference rounded once.

### [ ] W7. The products on NVIDIA {#pattern-products}
**Do.** krn's tile GEMM on NVIDIA uses tensor-core tiles and staged loads (Triton's `num_stages`), with the tile and stage counts searched by W4.

**Needs.** Step E of slot 2, W4.

**Deliver.** L1_001_square_matmul's `_krn.py` within 1.3 times cuBLAS at `f32` and `bf16`; it takes 20 to 33 ms today against 2.4.

**Check.** The ladder of W0 for matmul.

### The short forms, W5's targets {#short-forms .contract}

Owner, 2026-11-24: "two versions at most", with the scheduled kernel kept. Each example keeps two krn versions: `_krn.py`, the written kernel, which is today's hand-scheduled form (until 2026-11-24 `_krn_fast.py`), and `_krn_library.py`, the library call. The short bodies these six examples had as `_krn.py` are kept here verbatim, as of 2026-11-24, uncommitted edits included. They are what W5 must compile to the speed of the scheduled `_krn.py`; when one does, it replaces that file's body, and the hand schedule leaves the tree.

#### L1_023_softmax

```python
"""KernelBench level 1, problem 23 in krn, the written-kernel route: the softmax of each row, one item per row.
An item walks its row once with the online maximum and scaled sum, then walks it again to write the normalized values.
The accumulator type is the argument `acc`, f32 here.
The tile form, four rows per block in 1024-column chunks, is `_krn_fast.py`.
`_krn_library.py` is the library route, `x.softmax(axis=1)`.
"""

import numpy as np
from kbench import setup

from krn import Matrix, T, items, kernel, math, tensor

ACC = T.f32


@kernel
def softmax_rows[E: T.fp, A: T.fp](x: Matrix[E], y: Matrix[E], acc: type[A]) -> None:
    for r in items(x.shape[0]):
        peak = x[r, 0].to(acc)
        total = acc(0)
        for c in range(x.shape[1]):
            new = max(peak, x[r, c].to(acc))
            total = total * math.exp(peak - new) + math.exp(x[r, c].to(acc) - new)
            peak = new
        for c in range(x.shape[1]):
            y[r, c] = (math.exp(x[r, c].to(acc) - peak) / total).to(y.dtype)


@setup
def check(data, bench, device):
    (x,) = data.inputs
    y = tensor(np.zeros(x.shape, x.dtype), device=device)
    bench(softmax_rows[device])(tensor(x, device=device), y, acc=ACC)
    data.check(y.numpy())
```

#### L1_024_log_softmax

```python
"""KernelBench level 1, problem 24 in krn: one item per row. The item walks its row once with the online maximum and
scaled sum, then walks it again to write each value minus the maximum minus the log of the sum.
"""

from kbench import setup

import krn
from krn import Matrix, T, items, kernel, math


@kernel
def log_softmax_rows(x: Matrix[T.f32], y: Matrix[T.f32]) -> None:
    for r in items(x.shape[0]):
        peak = x[r, 0]
        total = T.f32(0)
        for c in range(x.shape[1]):
            new = max(peak, x[r, c])
            total = total * math.exp(peak - new) + math.exp(x[r, c] - new)
            peak = new
        for c in range(x.shape[1]):
            y[r, c] = x[r, c] - peak - math.log(total)


@setup
def check(data, bench, device):
    (x,) = data.inputs
    y = krn.empty((x.shape[0], x.shape[1]), dtype=T.f32, device=device)
    bench(log_softmax_rows)(krn.tensor(x, device=device), y)
    data.check(y.numpy())
```

#### L1_040_layernorm

```python
"""KernelBench level 1, problem 40 in krn, the written-kernel route: LayerNorm over the three trailing axes. The host
flattens each sample to one row, a view for contiguous input, and one block normalizes a row. The block's lanes share
the row, lane k taking columns k, k + lanes and so on, and meet in two block reductions: the sum for the mean, then the
centered sum of squares for the variance. A third walk writes the normalized values.
The accumulator type is the argument `acc`, f32 here."""

from kbench import setup

import krn
from krn import Blocks, Const, Matrix, block, cg, kernel, math
from krn import types as T

LANES = 1024
ACC = T.f32


@kernel
def layer_norm_rows[E: T.fp, A: T.fp](x: Matrix[E], y: Matrix[E], lanes: Const[int], acc: type[A]) -> None:
    group = cg.this_thread_block()
    r, lane = block.index().x, block.thread_rank()
    total = acc(0)
    for c in range(lane, x.shape[1], lanes):
        total += x[r, c].to(acc)
    mean = group.reduce(total, cg.plus) / x.shape[1]
    squares = acc(0)
    for c in range(lane, x.shape[1], lanes):
        squares += (x[r, c].to(acc) - mean) * (x[r, c].to(acc) - mean)
    scale = math.rsqrt(group.reduce(squares, cg.plus) / x.shape[1] + 1e-5)
    for c in range(lane, x.shape[1], lanes):
        y[r, c] = ((x[r, c].to(acc) - mean) * scale).to(y.dtype)


@setup
def check(data, bench, device):
    (x,) = data.inputs
    rows = krn.tensor(x.reshape(x.shape[0], -1), device=device)
    y = krn.empty(rows.shape, dtype=rows.dtype, device=device)
    bench(layer_norm_rows[device])(rows, y, LANES, launch=Blocks(x.shape[0], threads=LANES), acc=ACC)
    data.check(y.numpy().reshape(x.shape))
```

#### L1_047_sum_over_a_dimension

```python
"""KernelBench level 1, problem 47 in krn, the written-kernel route: the sum over the middle axis, one item per output
element. Each item folds its column in order, and neighboring items read neighboring columns. The tile form, 64 columns
per block with 64-row tiles, is `_krn_fast.py`.
"""

import numpy as np
from kbench import setup

from krn import T, Tensor, items, kernel, tensor


@kernel
def sum_dim1(x: Tensor[T.f32, T.L[3]], out: Tensor[T.f32, T.L[3]]) -> None:
    for b, c in items(out.shape[0], out.shape[2]):
        out[b, 0, c] = sum(x[b, r, c] for r in range(x.shape[1]))


@setup
def check(data, bench, device):
    (x,) = data.inputs
    out = tensor(np.zeros((x.shape[0], 1, x.shape[2]), np.float32), device=device)
    bench(sum_dim1[device])(tensor(x, device=device), out)
    data.check(out.numpy())
```

#### L1_088_mingpt_new_gelu

```python
"""KernelBench level 1, problem 88 in krn, the written-kernel route: MinGPT's tanh GELU, one item per element, written
to an out-parameter. The constant 0.7978845608028654 is sqrt(2 / pi). The tile form, 4 rows by 1024 columns per block,
is `_krn_fast.py`.
"""

from kbench import setup

import krn
from krn import Matrix, T, items, kernel, math


@kernel
def new_gelu(x: Matrix[T.f32], y: Matrix[T.f32]) -> None:
    for r, c in items(x.shape[0], x.shape[1]):
        v = x[r, c]
        y[r, c] = 0.5 * v * (1.0 + math.tanh(0.7978845608028654 * (v + 0.044715 * v * v * v)))


@setup
def check(data, bench, device):
    (x,) = data.inputs
    y = krn.empty((x.shape[0], x.shape[1]), dtype=T.f32, device=device)
    bench(new_gelu)(krn.tensor(x, device=device), y)
    data.check(y.numpy())
```

#### L1_089_cumsum

```python
"""KernelBench level 1, problem 89 in krn, the written-kernel route: the running sum along each row, one item per row.
An item carries its total down the row and writes each prefix as it reaches it. The block scan over 256-lane chunks,
one block per row, is `_krn_fast.py`. `_krn_library.py` is the library route, `x.cumsum(axis=1)`.
The accumulator type is the argument `acc`, f32 here, and the output's type is its own.
"""

from kbench import setup

from krn import Matrix, T, empty, items, kernel, tensor

ACC = T.f32


@kernel
def cumsum_rows[E: T.fp, D: T.fp, A: T.fp](x: Matrix[E], out: Matrix[D], acc: type[A]) -> None:
    for r in items(x.shape[0]):
        total = acc(0)
        for c in range(x.shape[1]):
            total += x[r, c].to(acc)
            out[r, c] = total.to(out.dtype)


def _output_type(x, dtype):
    """f32 for an input under 2 bytes, since a running sum below 16 bits does not fit its type; else `dtype`."""
    return T.f32 if x.dtype.itemsize < 2 else dtype


@setup
def check(data, bench, device):
    (x,) = data.inputs
    held = tensor(x, device=device)
    out = empty(x.shape, dtype=_output_type(x, held.dtype), device=device)
    bench(cumsum_rows[device])(held, out, acc=ACC)
    data.check(out.numpy())
```
