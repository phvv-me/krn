## [ ] Winning patterns: simple, repeatable schedules {#winning-patterns}
Depends: #schedule-launch #launch-argument-block
Refs: ../05-profiling/autotuning.md, ../05-profiling/bench-languages.md, ../03-compiler/specialization-contracts.md, ../17-tuning/tuning-from-first-principles.md
Gate: On every rung of a two-axis ladder (row count by row length) at `f32`, `bf16`, `f8e4m3fn` and `f4e2m1fn`, the short krn body of each problem ([#short-forms](#short-forms)) is fastest or within the noise of the fastest language on the RTX 4090. That holds for gelu, cumsum, layernorm and softmax, each short body then replacing the scheduled `_krn.py` it compiles to, and every schedule choice is shown by `explain()`.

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

### Catalog, 2026-11-22 {#pattern-catalog}
| | Pattern | Seen in | Effect measured | Where it belongs |
|---|---|---|---|---|
| P1 | Cut a long row into chunks, one block each, then combine the partials | krn `_krn_fast` layernorm and softmax; Triton's layernorm, which copied it | Triton fp4 2.09 to 0.245 ms | W5 |
| P2 | The second pass takes the chunks in reverse, reading what the first left in L2 | Triton A/B; krn layernorm | Triton 3 to 12%; krn fp4 264 to 226 µs, fp8 237 to 172 µs (unflushed) | W5, a grid-order dimension |
| P3 | Enough chunks to fill the card | Triton A/B, rows of 4M | 256 a row beat 128 by 0.4 to 2.4% and 64 by up to 11% | W4, a searched dimension |
| P4 | 16 bytes a lane in one vector load and store | krn's wide tile store; Triton | gelu fp4 at the speed of a krn copy | W3, an IR pass specialized on alignment |

### What to bring from Triton and Helion {#pattern-borrow .contract}
**From Triton.**
- **Specialization on argument facts.** Pointer alignment to 16 bytes, integer divisibility by 16, and a value of 1 enter the key, so vector access needs no run-time check or scalar fallback.
- **Derived constants.** Like `triton.heuristics`, an even split is computed from the arguments and specializes the kernel without masks.
- **Masked edges.** A load or store at a tile edge is masked, with a fill value, and needs no failure state.
- **Searched configurations.** `autotune(configs, key)` keeps a cache per key, with pruning before timing.
- **Program-order remaps.** Grouped ordering for L2 and persistent loops.
- **Pipelined loads.** Staged loads in loops (`num_stages`) for the products.

### [ ] W0. The scaling ladder in two axes {#pattern-ladder}
**Do.**
- Extend kbench's ladder (`--bench-ladder`, `scaling.py`), which climbs only the batch axis, to a grid of row count by row length, spanning 2^14 to 2^30 elements at each of the four types.
- Fit, per language, the floor, the asymptotic rate and the half-rate work.
- Plot time against bytes, one curve a language.

### [ ] W1. The pattern catalog {#pattern-study}
**Do.** Apply #pattern-method to every cell of W0 that krn does not win, and fill #pattern-catalog.

### [ ] W2. One launch plan a signature {#pattern-launch-plan}
**Do.**
- Fold `Kernel.recent`, the launcher's repeats (`_internals/launch/repeat.py`) and `CoreKernel`'s configuration and packed arguments into one plan object, built at the first call of a signature.
- The plan checks the identity of the tensors and one settings stamp, then calls the native launch.

### [ ] W3. Specialization on facts, vectors as a pass {#pattern-facts}
**Do.**
- Alignment and divisibility of each tensor and integer argument, and derived constants such as an even split, enter the specialization key (#specialization-contracts).
- Vector access moves from the printer's pattern in `_internals/nvvm/tiles.py` to an IR pass. The pass runs after the code is simplified, so a named tile and a reduction's loads get 16-byte access too.

### [ ] W4. Schedule search over launch-configuration candidates {#pattern-search}
**Do.**
- Constants are not tunable (owner, 2026-11-26), so no `Const` parameter declares candidates: the candidates are launch configuration (tiles, blocks, the chunk count). `tune="search"` times them once per device, shape class and type, inside a budget, and writes level 4 of #schedule-levels.
- `explain()` names the winner and can print it as a pinned value.

### [ ] N. `normalize`: one function for every normalization {#pattern-normalize .contract}
**From the owner, 2026-11-22.** "Instead of doing just layer norm, could we have a general normalization function that accepts several sorts of metrics and distance functions and works in a more generalized way? And then we can create, of course, a few specializations that optimize for certain kinds of distances, maybe, or certain kinds of shapes."

### Strategies and measured defaults {#pattern-decide .contract}
**From the owner, 2026-11-22.** "The problem with bucketing is that we are forcing some tuning parameters. ... A sum on an axis: very small, per thread; intermediate, warp cooperation; very large, a block and a prefix sum. But this depends also on the other axis of the tensor: billions of small vectors, a few large vectors, or thousands of large vectors." The approaches can be predefined. Whether their boundaries can be preselected for each size and type is the open question, and the scaling-law analysis answers it. "When I mention optimization, it is not that the default version has to be the fastest, but that it is possible just by changing a few arguments to get the fastest version for a specific data type or scenario." Also a generalized default argument: per data type or device, a table of the arguments to use as default.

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

### [~] W5. Reduction and scan schedules derived from the short body {#pattern-split}
**State, 2026-11-26.** Built in the IL copy as the chunks pass: a declared reduction, scan or one-pass pair over a long
axis splits into phases separated by a device barrier, each phase a launch sharing workspaces (cooperative launch not
yet). A rows loop is planned by the row's size class (a thread, a group, a block per row, or chunks). The chunk count
comes from `Target.resident_blocks` and the row count's power-of-two bucket. The examples went back to their short
bodies (the hand splits are kept as the speed reference in `/tmp/krn/il/hand-split/`). Round 4 showed the family
kernels at batch 1 still on one thread, because the row count was built inside the loop; the fix lands in window 4,

### [ ] W6. Narrow-type tables generalized {#pattern-tables}
**Do.**
- A pure elementwise expression of one input of 8 bits or fewer, whatever its length, is folded at compile time into one table of its result, rounded once.
- fp4 decodes by a byte permute of a 16-entry register table.
- An expression of two fp4 operands reads a 256-entry table.
- fp8 pairs and every accumulation convert to `f32`, as the reduction contract says.

### [ ] W7. The products on NVIDIA {#pattern-products}
**Do.** krn's tile GEMM on NVIDIA uses tensor-core tiles and staged loads (Triton's `num_stages`), with the tile and stage counts searched by W4.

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

#### L1_024_log_softmax

```python
"""KernelBench level 1, problem 24 in krn: one item per row. The item walks its row once with the online maximum and
scaled sum, then walks it again to write each value minus the maximum minus the log of the sum.
"""

#### L1_040_layernorm

```python
"""KernelBench level 1, problem 40 in krn, the written-kernel route: LayerNorm over the three trailing axes. The host
flattens each sample to one row, a view for contiguous input, and one block normalizes a row. The block's lanes share
the row, lane k taking columns k, k + lanes and so on, and meet in two block reductions: the sum for the mean, then the
centered sum of squares for the variance. A third walk writes the normalized values.
The accumulator type is the argument `acc`, f32 here."""

#### L1_047_sum_over_a_dimension

```python
"""KernelBench level 1, problem 47 in krn, the written-kernel route: the sum over the middle axis, one item per output
element. Each item folds its column in order, and neighboring items read neighboring columns. The tile form, 64 columns
per block with 64-row tiles, is `_krn_fast.py`.
"""

#### L1_088_mingpt_new_gelu

```python
"""KernelBench level 1, problem 88 in krn, the written-kernel route: MinGPT's tanh GELU, one item per element, written
to an out-parameter. The constant 0.7978845608028654 is sqrt(2 / pi). The tile form, 4 rows by 1024 columns per block,
is `_krn_fast.py`.
"""

#### L1_089_cumsum

```python
"""KernelBench level 1, problem 89 in krn, the written-kernel route: the running sum along each row, one item per row.
An item carries its total down the row and writes each prefix as it reaches it. The block scan over 256-lane chunks,
one block per row, is `_krn_fast.py`. `_krn_library.py` is the library route, `x.cumsum(axis=1)`.
The accumulator type is the argument `acc`, f32 here, and the output's type is its own.
"""
