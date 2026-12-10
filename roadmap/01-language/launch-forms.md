# Launch forms: device, tile sizes and search spaces {#launch-forms}

The owner, 2026-12-01: "On tiling and config, can't we just pass them inside brackets as python int and slices, for
example, kernel[64, 32] or kernel[(1,2,3), (22,1)] or kernel[2:30:2]?"; then "We don't need to pass device to kernel.
That is decided based on the inputs if it will work or not, otherwise it crashes. We should compare several cases and
do what minimizes token count, keeping things comprehensible. Another option is to pass inside @kernel[...]; make a
few small samples of all this first and then you can build. However, double check if the is really is priority and
organize the tasks accordingly".

## The samples {#launch-samples}

One tiled GEMM written seven ways, each with a call at the default sizes and a call that overrides them, and one SAXPY
launched with and without a device. Counted 2026-12-01 by kbench's two tokenizers on the minimized code (the
leaderboard's size metric, the geometric mean of DeepSeek V4.1 and Kimi K3.1):

| Form | Kernel | Whole sample |
|---|---|---|
| 1. sizes as keyword arguments, `gemm(a, b, bm=64, bn=64, bk=16)` (today) | 85.5 | 131.5 |
| 2. ints in the call's brackets, `gemm[64, 64, 16](a, b)` | 85.5 | 126.5 |
| 3. defaults in `@kernel[128, 128, 32]`, overrides in brackets | 85.5 | 126.5 |
| 4. a launch object, `gemm[Tiles(64, 64, 16)](a, b)` | 85.5 | 131.0 |
| 5. a settings struct, `gemm[Tiling(bm=64, bn=64, bk=16)](a, b)` | 83.5 | 157.5 |
| 6. sizes the compiler picks, `block.tile()` and `pipelined(n)`, override `gemm[64, 64, 16]` | 72.5 | 113.5 |
| 7. a search space, `gemm[(64, 128), 64, 16:64:16](a, b)`; as keywords | 85.5 | 132.5; 135.5 |
| SAXPY with `[device]` and `krn.tensor(..., device=device)` | 25.0 | 74.5 |
| SAXPY where the inputs decide | 25.0 | 43.0 |

What they show:

- **The device is the largest saving**: 42% of a small example. A call runs where its tensors live, host arrays on the
  current device (`krn.device()`, or `with device:`), and a mix of devices is refused by name (rule 8), so the bracket
  adds nothing. 1,457 launches spell `kernel[device](...)` today: 357 in the examples, 1,073 in the tests and 27 in
  `src`; an every-device test becomes `for device in krn.devices(): with device: ...`.
- **Sizes the compiler picks save the most in a kernel**: 15% of its tokens, since no size is named twice. They are
  also the performance-sensitive change: the default must be as fast as the sizes a person picks, measured per device,
  number type and size class (rule 54), as `@` already picks its route.
- **The bracket syntax itself barely matters**: 5 tokens an override against keywords. Brackets keep the call for the
  data, rule 7's "tile sizes are launch configuration, never kernel arguments", and they are the one form that also
  overrides form 6, where the sizes have no names. Positional ints need the reader to know the order, which is the
  order the kernel uses them; Python takes no keywords in brackets (PEP 637 was rejected).
- **`@kernel[...]` adds nothing**: the same tokens as form 2, with the defaults moved away from the parameters they
  set.
- **The settings struct is the most tokens** (+20%), and goes.
- **A search space is a tuning tool**, worth its few tokens only for experiments and the leaderboard's tuning budget.

## The decision {#launch-decision}

No device in a call. Tile sizes are the compiler's by default (form 6), with ints in the call's brackets as the one
override (form 2); until the planner exists, a kernel names its sizes as int parameters with defaults and the brackets
fill them in order. Tuples and slices in the same brackets give a search space once autotuning exists. No `@kernel[...]`,
no launch object for sizes, no settings struct.

## The order {#launch-order}

The public API refactor comes first (the owner, 2026-12-01: "the rfactor of the public api is more important, so do
that first"), inside it the cheap changes with the largest saving first, and the performance-sensitive change waits
for its measurements:

1. Finish the `Const` removal: the full Mac suite on the final tree (passed), then the examples on the cards, which
   run with step 2's suites.
2. Built 2026-12-01, the suites on the Mac and silo pending. The device out of the call: `Kernel.__getitem__` loses
   the device, and a codemod over the syntax tree rewrites the 1,457 launches (inputs decide, `with device:` where a
   test runs every device), checked by the whole suite on the Mac and the cards.
3. Built 2026-12-01, the same suites pending. The configuration bracket out (`kernel[Config(...)]`, the default struct a call leaves out,
   `run.config`, the generic `Kernel[P, R, S, Q]` in 17 places), and ints in the brackets as the override of a
   kernel's sizes: `k[64, 32]` fills the int parameters that have defaults in their order, beside a launch geometry
   if one is named, and a size named both in the brackets and in the call is refused. `MatmulTiling` became
   `matmul_epilogue`'s own parameters, which showed that a bool parameter the call keys was still passed as a runtime
   u1, which the Apple GPU refuses (example 620): a keyed bool is now folded and passed as nothing, as a folded struct
   field is.
   A review of steps 2 and 3 (2026-12-01) fixed: sizes added twice under `krn.record()`/`krn.replay()`; NumPy
   integer sizes refused; sizes of zero or less accepted; `Bound.rebind` dropping the bracket's sizes; receipts naming
   arguments by the IR's parameters, which shift once a bool folds; library launches (`krn.lib` convolution, scans,
   batched `ein`, the widening copy of `matmul`) losing their pin to the input's device, now `with x.device:`; an int
   on a float struct field folding as an int; `a * b + c` computing `a * b` narrower than `c + a * b`; `items(x)`
   refusing tensors of rank 4 and 5; 39 leaderboard launches still spelling `kernel[device]`. Fixed after it, the same
   day: a NumPy bool folds as a Python bool does; a positional-only int parameter takes no bracket size; the library
   product refuses a bias of another type than its output by name, before any body; and a kept hot launch serves only
   values of the same type and bits (`same_value`), which fixed a call with -0.0 after three with 0.0 replaying 0.0
   on the Apple GPU, a bug the committed tree has.
4. The token sweep of the examples (#cleanup): the 563 optional annotations, the `krn.tensor` wrappers that only
   place data, the explicit launches the output and the tile infer. Started 2026-12-01, counted by kbench's
   tokenizers over the 208 working examples: 136,792 tokens at HEAD, 135,033 after steps 2 and 3, 129,874 now
   (-5.1%). A codemod dropped the array annotations of entry kernels where the inputs decide (913 in 160 examples;
   18 examples whose annotations refuse, fix an extent or name a non-array argument kept theirs), and 315
   `device=` keywords inside `with device:` or under a name bound to `krn.device()`. Every changed example ran on
   the M4 Pro; 298 fails on the receipt issue of [reproducibility](../05-profiling/reproducibility.md). Left: the
   `krn.tensor` wrappers (286), the explicit `launch=` (89) and the scalar annotations (118), each a change of what
   an example shows, so by hand.
5. Sizes the compiler picks (form 6), on the performance track after the BEST campaign exists, accepted only where a
   replicated campaign finds the default within the equivalence region of the best hand-picked sizes.
6. Search spaces in brackets, with autotuning and the leaderboard's tuning budget (benchmark rule 5).
