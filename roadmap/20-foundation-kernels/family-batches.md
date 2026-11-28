# [~] Family batches: the live task list {#family-batches}

**From the owner, 2026-11-27.** "Look into more examples we could merge to make general functions with multiple
specializations and work on them in batches ... keep track of the tasks so we can stay organized." Each batch builds
one family kernel in `krn.lib` with its varying parts as parameters, lands its oracle (reference and tolerance) as the
contract, moves its examples onto it, and reports, per folder and dtype, the time against the competitors (kbench mid
on apple_m4; performance first) and the kernel tokens (`krn-tokens`, before and after; second). Everything here is in
the tree's working copy, uncommitted until the owner says so.

Marks: `[x]` done and measured, `[~]` in progress, `[ ]` not started. The manager updates this file as each task moves.

A batch ends with its folders typed (`[types]` at float16, bfloat16, float8_e4m3fn and float4_e2m1fn, the family kernel
being generic over the element type) and a campaign of them on every owned device, tracked in
[board campaigns](../05-profiling/board-campaigns.md) (owner, 2026-11-27).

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
  axis is the cut one is cut, an arange along another axis is left whole, and a tile raise (log-sum-exp's row checks)
  runs in the phase that tests it. kbench mid: cross entropy 1.32 ms (Mojo 0.59, 2.2x), triplet 7.25 (Mojo 1.78, 4.1x):
  all seven losses now run at mid. Triplet reads at about 53 GB/s; its plan keeps tiles in shared memory (to look at).
  A `max(int, *())` slip broke every rank-1 row for an hour: the 178 rows tests did not reach it (their reductions are
  rank 2 and row-local), the smokes did, so a chunks change needs the smokes and the full suites, not the rows tests.
- [x] The max and min folders (L1_049, 053) on declared reductions (`x[b, :, c].max()`), 2026-11-27: correct, 14.2 ms
  at mid (16.6 with the hand loops), three lines a kernel.
- [ ] Argmax and argmin (L1_051, 052) stay on their hand loops: the declared `argmax` (capture builds a maximum, a
  comparison with an arange and a minimum) was correct at small but overran the 3 s run at mid. Next: lower it as one
  fold of (value, index), the `TileFold` ARGMAX and ARGMIN kinds, then move the two folders.
- [ ] `axis=` as a tuple or None on every reduction (capture refuses a tuple argument and a None literal today), with
  `var`, `std` (`correction=0`) and `norm(p)`; the same fold underneath.
- [ ] Sum, mean, max, min over a middle dimension (L1_047, 048 and the four above: 14.6 to 16.6 ms, torch 4.9): a
  column schedule, lanes along the contiguous axis and the reduced axis split over the block's simdgroups, combined
  through shared memory. Keeping the items loop was tried and ran 18.8 ms.
- [x] Measured 2026-11-27 (kbench mid, krn; tokens against `tokens-20261127T013101Z.json`): the seven losses run
  (all failed before): mse 9.57, huber 9.88, kl_div 4.74, hinge 9.53, cross entropy 1.32, triplet 7.25 ms, 1.9x to 4.1x
  the fastest; max and min over a dimension 14.2 ms (16.6) and 52 kernel tokens (70). Left open in this batch, by
  weight: the column schedule (6 folders at 3x), argmax as one fold (2 folders), `axis=` as a tuple or None (surface
  and tokens; capture is at its 10,500-line ceiling, so it waits for the old path's retirement or a measured trim).

## Batch 2, map {#batch-2}
- [x] A fast default `erf` for Apple f32, 2026-11-27: `erf` is `RealVersioned` (a new form in `_internals/forms.py`
  that shares `Versioned`'s mechanics over the reals); the approximate version on Apple is x P(x²) below 0.921875 and
  1 - exp(t Q(t)) to 3.92 (P of degree 5, Q of 9, fitted here against scipy's float64 erf), no division, no branch;
  2.471 units at most over every normal f32 below 4 on the M4 Pro (the precise one 1.677), stated as
  `erf.within(f32, approx={Apple: 2.5}, precise={Apple: 1.68})`. kbench mid gelu: f32 7.36 ms (15.9; Mojo 7.04, 1.05x),
  bf16 3.80 (15.7; torch 3.65, 1.04x), both within the 1.10 bar now. E1_erf and N5 pass; 280 math and elementwise
  integration tests pass but the two the tree already fails. NVIDIA and the CPU keep the precise version until
  measured there.
- [~] Baseline, 2026-11-27 (kbench mid, apple_m4, f32, 45 folders, records in `tmp/bench/batch2-baseline`): the E1
  and E2 maps run at about 100 GB/s, as Mojo does, so the schedule is not the gap: 19 of 29 are within 1.10 of the
  fastest (5 of them faster: cos 0.68, tan 0.73, atan 0.76, gammaln 0.87, sin 0.91). The gaps are the functions
  themselves: erfinv 19.6x (four Newton steps after Giles's estimate; Mojo runs Giles's estimate alone, inside the
  folder's 5e-6), i0 9.7x, erfc 3.0x, sinh 1.8x, gamma 1.7x, expm1 1.5x, asin 1.3x, digamma 1.2x. Torch fails expm1
  and ndtr (tolerance) and runs over the bound in gelu and softsign. MLX has no rows: it lives in the `bench-metal`
  environment and this loop ran everything in krn's; the board campaigns run each language in its own. The L1
  activations run at about 209 GB/s on the items loop, Mojo at about 230: 1.09 to 1.11 (gelu's tiles 218 GB/s, 1.06).
- [x] Fast versions for the functions above and three more (2026-11-27, in the working copy): erfinv, j0, j1, i0, i0e,
  i1, i1e, erfc, ndtr, gamma, gammaln, digamma and expm1 take `method=`, their approximate f32 version on an Apple GPU
  fitted here and swept on the M4 Pro. kbench mid against the board's fastest: 0.80 to 1.0 for j0, j1, erfc, ndtr,
  gamma, gammaln, expm1, erfinv; i0e 1.05, i1 1.17, digamma 1.24, i0 1.26 (from 1.2 to 22). Details and the bugs found
  on the way are in [board campaigns](../05-profiling/board-campaigns.md#board-found).
- [~] One family kernel for the elementwise maps (2026-11-27): `krn.lib.maps.each(x, y, fn, acc)` over the flat
  storage, `fn` a `krn.math` function, a caller's kernel or a `partial` of either, computed in `acc` and rounded once.
  40 folders moved (the E1 and E2 functions, 11 activations), each at float16, bfloat16, float8_e4m3fn and
  float4_e2m1fn too. Left on their own kernels: gelu (typed tiles, 1.06), MinGPT's gelu (tiles), vector add (two
  inputs), matrix scalar and grayscale. A `Form` (`math.erf`) already passes as a kernel argument
  (`_internals/launch/capture.py`, `operations`), so a folder can name its function without a wrapper kernel.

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
  a size-1 axis and a channel tile never crosses a group; each output tile sums, over the valid taps and the channel
  steps, products of a weight tile and an input tile read straight from the tensors (no gathered copy). A transposed
  convolution of stride 1 is the plain one over the flipped kernel with its channels swapped; padding is loop bounds
  on the rows and masked reads on the columns. Matches torch in float64 over 12 cases (ranks 1 to 3, padding,
  dilation, groups, row stride, pointwise, five transposed); 22 folders moved, each its folder's check at small.
- [x] Why the hand-written versions overran (L1_063 at mid): the IL refuses a tile of a block-shared array, so they
  took the fallback path at 127 to 234 GFLOP/s (over 300 ms a call; MLX 17). Measured on the way to the family's
  37.6 ms (from 76): weights relaid once a call so a tile row is contiguous (76 to 65); the taps nested around the
  product loop cost a third (a nested loop rebuilds the product's state), and a flat loop's four divisions a step by
  run-time extents cost as much again, so the tap and the channel are loop-carried counters (65 to 37.6). Not the
  cost: edges (1022 against 1024 columns), the rank of the views, `pipelined` against `range`, direct device loads,
  channels-last input (slower). krn's own matmul runs the same GEMM in 18.6 ms, so the product is not the limit.
- [~] Two more kernels in the family (2026-11-27): pointwise (a 1 x 1 kernel of stride 1, no padding) as one product
  per image and group over the flattened pixels, and depthwise (one group a channel, stride 1) as one channel a
  block with a tile of 8 rows by 64 columns, each tap a scalar weight times the shifted input tile. The depthwise read
  needs `.pad[0, 0](0.0)`: a read past an edge is an invalid lane, an operation on it stays invalid and a store skips
  it, so without the pad every output that touched a padding column was left unwritten (the product path stages its
  operands with `zero_invalid`, so it never showed). 18 torch cases match; 27 folders on the family, all correct at
  small. kbench mid, krn on the M4 Pro: L1_054 12.3 ms, 064 6.7, 065 22.4, 067 6.3, 071 9.9, 074 4.9, 080 18.6, 082
  14.5, 083 3.2, 086 18.5, 087 16.4; the other 16 exceed the protocol's 3 s (about 125 calls, so over 24 ms a call).
  L1_063 takes 37.6 ms (MLX 17.1): the same kernel on rank-4 views without the flip takes 30.1, and krn's matmul the
  same GEMM 18.6.
- [ ] Next for the family's speed, IL work that every family shares: per-element addresses and edge checks in the
  elementwise path (depthwise L1_084 runs 41.8 ms where its bytes take about 4), shifted reads that fall off the
  vector path, products nested in loops that rebuild their state, `.start` of a `pipelined` slice (one pipelined loop
  over the taps), a strided tile read (L1_050, 076 and the 6 strided transposed folders, refused by name today), and a
  tile operation under a block-uniform `if`.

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
  (`T.acc` of it); inside `+=` a float narrower than the accumulator widens to it before it combines; a store rounds a
  float to its destination's float type. Integers meeting floats and integer narrowing stay explicit, and rule 49
  still governs unlike-dtype products. Checked against NumPy (an f16 product into a dtype-less accumulator stored to
  f16 is within half a spacing; an f16 weighted sum is off 0.05 where an f16 accumulator is off 8.9; a literal-seeded
  f16 sum gives 409.5 where f16 stalls at 256). The convolution kernels lost every cast, their window a struct of
  `Const[int]` fields the kernel folds (plain int fields came over as 64-bit and cost 10%), and run L1_063 mid in
  35.1 ms (37.5 with the casts); the matmul folders, N3 and two library modules lost theirs.
- [~] Owner, 2026-11-27: "no manual casts, especially to hardcoded numbers ... a specific part of the compiler trying
  to do that based on the input data and first usage". Built in the second copy: capture's type inference re-captures
  a kernel whose literal local is read before its first typed value, declaring the local in that type from its first
  assignment (`LocalType`, beside `ReturnedDtype`); C's usual arithmetic conversions, so an integer meeting a float
  takes its type (f32 beside a Python float), an integer stored into a float tensor converts, and the arms of a
  conditional convert as `?:` does; a `range` variable between two counts is a count. The checkers read the same
  model from the stubs (number types, a group `reduce` and the cg operators, the one-operand math forms, `max`/`min`,
  element and tile stores), with `@overload` stubs over a plain body now allowed on struct methods. ty, pyrefly and
  mypy cannot type a kernel (its types are the call's run-time dtypes), so they check the cast-free source. The
  leaderboard's krn versions keep only casts that change a value: GM_03's float code truncated to a bin, L1_099's and
  the library's upcasts that state an f32 compute precision, L1_026's declared rounding. Written casts against the
  0.0.2 copy: leaderboard krn versions outside F and N 220 to 3, library (`la`, `lib`) 75 to 41 (seeds, store
  roundings, the matmul epilogue's `wide` flag), examples 165 to 136 (the float seeds and store roundings of 19).
  Gate 2026-11-27 on the M4 Pro: ruff, format, pyrefly and ty clean; device-free 236 passed; 311 typing, group, ein
  and library device tests pass after two count fixes the new `test_normalize` cases exposed; leaderboard at small
  329 correct, the two known failures (E2_erfinv fp8, N2 uint16).
- [~] 2026-11-28, the leftovers, in the second copy. A literal local takes the type of its first typed use, not only
  of its first typed value: a read beside a typed partner, a typed store, or a typed context its value reaches inside
  an expression, outside an index, by kind (a Python int only an integer type), through a helper's `return` too
  (`literal_vars`, `type_first_use`); `partials.middle` and a compaction flag set only by literals need no cast. A
  store converts as a C assignment does where no value is lost: a bool and an integer into an integer that holds every
  value (`widens_to`), so `out[i] = c` replaces `T.u32(1) if c else T.u32(0)`. The group collectives carry one typed
  face, on `Group` (overloads over plain methods that call each group's private `_reduce`, `_inclusive_scan`,
  `_exclusive_scan`; the int-or-float literal face keeps an int an int), Subgroup holds the exclusive scan Tile and
  Coalesced repeated, and the recursion check reads (function, struct), so a base method a block and its tiles both
  run is dispatch. 21 more examples and C1 lost their casts; 121 and 127 now show the C conversion instead of a
  refusal. The two failures before 0.0.2 are fixed in both copies: E2_erfinv fp8 (kbench takes an infinite reference
  in a format without infinity as NaN or saturated, both OCP conversions; krn follows NVIDIA's `cvt.rn.satfinite`) and
  N2 uint16 (a real bug: Metal's round gave +0 for a negative x rounding to zero, so Apple's `round_away` takes the
  composite; kbench also stops holding integer outputs to a zero's sign). Old-path census (coverage with a `fallback`
  context, leaderboard small and 311 device tests on the M4 Pro): 98.6% and 96% of builds take the IL path; the
  fallback is reached by `Blocked`, `Try`, `FromFragment`, `tile.pad`, `Relayout`, `Conv`, one `for` form and Apple's
  warp votes; 1,778 of 20,177 run lines run only there, about 66k tokens in modules that run nothing else
  (`nvvm/tiles.py` alone 31k). RTX 5080 (silo): the conv copy's 227 examples ran, 216 passed; 121 and 127 failed
  by design (rewritten), and eight failed the same way in the 0.0.2 copy, now fixed in both and passing on the card
  (10 of 10 in each copy): the card test reads host-only examples (008, 022, 027, 808, 305, 315) by the tag they
  report (`HOST_ONLY`), 136 and 293 put the device tag first, 104 checks the cluster refusal only where a device has
  no clusters (sm_120a has them), 823 checks the share refusal by its remedy (each backend words the reason), and a
  DLPack element krn reads no type for is refused by DLPack's name (`float8_e4m3b11fnuz`, not code 9). The 311
  typing, group, ein and library device tests on the card: 310 passed; the one failure, also in the 0.0.2 copy, was
  the sparse product's refusal naming its dtypes by the type objects' repr, now `float16 and float32` (passing in both
  copies). The full `-m hardware` suite does not fit a session on one card (thousands of cases). Open: the IL
  for those eight forms, then deleting the fallback; the three batched products of `tensor_ein` as one.

## Carried from the IL build {#family-batches-carried}
- [ ] Owner decisions open: commit the IL (nothing is committed); copy the build's records and results from /tmp/krn/il
  into `evidence/` and ingest them into the lake (the copy was refused by the permission classifier).
- [ ] The IL fallbacks the census shows: reshape 6, blocked 4, try 3, a carried tile read at other coordinates 3,
  run-time lane masks 3, sub-byte 2, conv 1, relayout 1.
- [ ] Retire the old path (capture.py back under 10,040 lines) once every example takes the IL path.
- [ ] NVIDIA hosts (RTX 5080, RTX 4090) through mainboard; `elect.sync` for one-lane guards there.
- [ ] Calibrate `resident_blocks` per device (Apple 64 is the M4 Pro's; NVIDIA keeps the 2048 placeholder).
