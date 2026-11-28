# [~] Family batches: the live task list {#family-batches}

**From the owner, 2026-11-27.** "Look into more examples we could merge to make general functions with multiple
specializations and work on them in batches ... keep track of the tasks so we can stay organized." Each batch builds
one family kernel in `krn.lib` with its varying parts as parameters, lands its oracle (reference and tolerance) as the
contract, moves its examples onto it, and reports, per folder and dtype, the time against the competitors (kbench mid
on apple_m4; performance first) and the kernel tokens (`krn-tokens`, before and after; second). Everything here is in
the tree's working copy, uncommitted until the owner says so.

## Batch 0, Apple direct device loads {#batch-0}
- [x] Measured 2026-11-27 (9 matmul folders, kbench mid): correct, 4% to 18% slower on 7 of 9, so `DIRECT_GLOBAL`
  stays off in `il/passes/matrix.py`. Revisit when a simdgroup holds a larger register tile (ThunderMittens' design).

## Batch 1, reduce {#batch-1}
- [x] A reduction of a reduction of the same kind is one `TileFold` over both axes (pairs pass, `_chained`).
- [x] Tiles lowers a scalar `TileFold` over any axis set (`_Fold`, one `fold` routine shared with `TileReduce`).
- [x] Chunks cuts a fold over every axis along its first axis (`Plan.shape`); 4096 x 32768 in 3.74 ms, exact to 2e-8.
- [x] The losses mse, huber, kl_div and hinge run at mid (9.60, 9.88, 4.74, 9.53 ms; 1.9x to 2.8x the fastest).
- [x] Full suites 0 regressions (2341 pass against the tree's 2233), 178 rows device tests, gates 0.
- [x] Cross entropy and triplet margin (2026-11-27): a reduction along a later axis of a rank-2 tile is row-local, so
  chunks rebuilds it inside each chunk (no partials, no phase), only the crossing fold publishes, any tile whose first
- [x] The max and min folders (L1_049, 053) on declared reductions (`x[b, :, c].max()`), 2026-11-27: correct, 14.2 ms
- [ ] Argmax and argmin (L1_051, 052) stay on their hand loops: the declared `argmax` (capture builds a maximum, a
- [ ] `axis=` as a tuple or None on every reduction (capture refuses a tuple argument and a None literal today), with
- [ ] Sum, mean, max, min over a middle dimension (L1_047, 048 and the four above: 14.6 to 16.6 ms, torch 4.9): a
- [x] Measured 2026-11-27 (kbench mid, krn; tokens against `tokens-20261127T013101Z.json`): the seven losses run

## Batch 2, map {#batch-2}
- [x] A fast default `erf` for Apple f32, 2026-11-27: `erf` is `RealVersioned` (a new form in `_internals/forms.py`
  that shares `Versioned`'s mechanics over the reals); the approximate version on Apple is x P(x²) below 0.921875 and
  1 - exp(t Q(t)) to 3.92 (P of degree 5, Q of 9, fitted here against scipy's float64 erf), no division, no branch;
  2.471 units at most over every normal f32 below 4 on the M4 Pro (the precise one 1.677), stated as
  `erf.within(f32, approx={Apple: 2.5}, precise={Apple: 1.68})`. kbench mid gelu: f32 7.36 ms (15.9; Mojo 7.04, 1.05x),
  bf16 3.80 (15.7; torch 3.65, 1.04x), both within the 1.10 bar now. E1_erf and N5 pass; 280 math and elementwise
  integration tests pass but the two the tree already fails. NVIDIA and the CPU keep the precise version until
- [~] Baseline, 2026-11-27 (kbench mid, apple_m4, f32, 45 folders, records in `tmp/bench/batch2-baseline`): the E1
- [x] Fast versions for the functions above and three more (2026-11-27, in the working copy): erfinv, j0, j1, i0, i0e,
- [~] One family kernel for the elementwise maps (2026-11-27): `krn.lib.maps.each(x, y, fn, acc)` over the flat

## Batch 3, normalize, norm, standardize, soften {#batch-3}
- [ ] One statistics module (count, sum, mean and variance, max, log-sum-exp, sum of |x|^p, argmax over an axis set)
  that the families ask, gathered in one pass or several, whichever measures faster.
- [ ] Batch norm onto standardize (its axes are (N, H, W)); its atomic guard is in since window 5.
- [ ] The online folds read their elements as cheaply as the plain folds (the register frame `fold` uses), then one pass
  wherever it measures faster.

## Batch 4, scan {#batch-4}
- [ ] The cumulative sums: the first call exceeds 10 s at mid; cumprod stages 512 MB of shared memory. A long-row cut.

## Batch 5, pool {#batch-5}
- [ ] Block templates (`x.max[k, k](step=)`) on the IL path (a fallback today); the six pooling folders onto them.

## Batch 6, conv {#batch-6}
- [~] One conv family (rank 1 to 3, stride, padding, dilation, groups, transposed) routed through the product; the 36
  folders hold 8,264 tokens today. Built 2026-11-27 in a second copy (`/tmp/krn-conv`, kept apart from the release
  merge): `krn.lib.convolution.Conv(stride=, padding=, dilation=, groups=, transposed=)(x, w)` returns the output in
  PyTorch's layout (a value configured once and called, so a folder's version is `bench(Conv(padding=1))(x, w)`; the
  package holds `Conv`, the per-call geometry `Call`, the `Window` struct the kernels take by value, the kernels and
  their tile sizes, one class a module). One kernel over rank-6 views (images, groups, channels, depth, height, width), so a lower rank is
- [x] Why the hand-written versions overran (L1_063 at mid): the IL refuses a tile of a block-shared array, so they
- [~] Two more kernels in the family (2026-11-27): pointwise (a 1 x 1 kernel of stride 1, no padding) as one product
- [ ] Next for the family's speed, IL work that every family shares: per-element addresses and edge checks in the

## Batch 7, product and attention {#batch-7}
- [ ] The `@` route (library, device library, or krn's own matrix code), measured and cached; diagonal as a row scale,
  triangular as a masked product.
- [ ] Attention as product + soften + product, one schedule.

## Casts the compiler reads {#inferred-casts}
- [~] Owner, 2026-11-27: "we are doing too many manual castings ... the compiler will automatically identify which
  type it is based on the usage and the surrounding of the kernel itself ... based of course on the input types and
  the output types". CONTRIBUTING rule 52, built in the second copy (capture, the frontend stubs, the launch). Already
  inferred before: index casts in simple use, literal seeds, literals beside a typed partner. Added: a launch count (a
  block or thread index, a local holding one, counts, extents and non-negative literals combined) takes the signed
  integer it meets, and i32 beside a run-time Python int or a negative literal, the launch refusing more than
  2**31 - 1 blocks on an axis; `zeros(*extent)` with no type is an accumulator typed by its first accumulation
- [~] Owner, 2026-11-27: "no manual casts, especially to hardcoded numbers ... a specific part of the compiler trying
- [~] 2026-11-28, the leftovers, in the second copy. A literal local takes the type of its first typed use, not only

## Carried from the IL build {#family-batches-carried}
- [ ] Owner decisions open: commit the IL (nothing is committed); copy the build's records and results from /tmp/krn/il
  into `evidence/` and ingest them into the lake (the copy was refused by the permission classifier).
- [ ] The IL fallbacks the census shows: reshape 6, blocked 4, try 3, a carried tile read at other coordinates 3,
  run-time lane masks 3, sub-byte 2, conv 1, relayout 1.
- [ ] Retire the old path (capture.py back under 10,040 lines) once every example takes the IL path.
- [ ] NVIDIA hosts (RTX 5080, RTX 4090) through mainboard; `elect.sync` for one-lane guards there.
- [ ] Calibrate `resident_blocks` per device (Apple 64 is the M4 Pro's; NVIDIA keeps the 2048 placeholder).
