# krn.py roadmap: dated history

Every dated section the front page ([README.md](README.md)) has held, in the order it was moved here: each part
opens with the day of its move, and the last part is the newest. The parts moved until 2026-11-28 were cut on that
day to their first lines (full text: `git show 25b0d25:roadmap/history.md`), and the part of 2026-11-30 to the
first sentence of each item (full text: `git show 2828988:roadmap/README.md`, which also holds the page's earlier section on
how the work was run by a manager, feature leads and implementers). A section states what was true on its date:
several are stale, and the front page has the current state. Item ids (`#name`) are stable, so the links from here still resolve in the item files.

## State, 2026-11-28 (morning), as the front page held it until that evening

Each item keeps its first sentence; the full text is in git (`git show 2828988:roadmap/history.md`).

- **One tree, on `main`, nothing committed** (2026-11-28, after the reboot).
  - The Mac rebooted at 10:22 JST and `/tmp` went with it: the 0.0.2 copy (`/tmp/krn-work`), the conv copy
    (`/tmp/krn-conv`) and the manager's board scripts and logs (`/tmp/krn/il/manager`). silo's mirrors of the two
    copies (`src`, `tests`, `examples`, `pyproject.toml`, about 01:30 JST) survived and are in the lake under
    `krn/krn.py/evidence/working-copies/2026-11-28/`, with the tree as it stood before.
  - Owner, 2026-11-28: "we need to stop putting important stuff in tmp or in other folders and use mainboard lake from
    now on."
  - The conv mirror is the tree now (it is a strict successor of the tree and of the 0.0.2 copy: a three-way
    comparison found no file newer in either).
  - Committed on `main` with the owner's word (2026-11-28: "You can commit now and organize everything so that you can
    point to main"), unpushed: `b43a0ab` the base, `e667474` the math test, `1612a86` the leaderboard by pytest alone,
    `acd84d4` 6 test fixes.
  - Gate on the M4 Pro (2026-11-28): ruff, format, pyrefly and ty clean; the device-free tests pass; the hardware
    suite without the math table, 2,686 tests, failed 11, of which 6 are fixed.
  - silo (RTX 5080): its board parts 3 and 4 were cancelled with the owner's word, and it runs the same suite and
    every example on the committed base.
- **The owner's tasks of 2026-11-28, in order**: the list, in its state of 2026-11-30, is
  [owner-tasks.md](owner-tasks.md).
- **Working in the 0.0.2 copy** (2026-11-28): ruff, format, pyrefly and ty clean; the device-free tests pass.
  - The two leaderboard failures are correct at every type on the M4 Pro.
  - On the RTX 5080 (silo) the ten examples that failed there pass, and the sparse product tests pass (44).
- **Working in the conv copy** (2026-11-28):
  - Casts the compiler reads (rule 52, [#inferred-casts](20-foundation-kernels/family-batches.md#inferred-casts)): a
    literal local takes the type of its first typed value or its first typed use (a re-capture), integers meet floats
    by C's arithmetic conversions (a conditional's arms included), a store converts where no value is lost, launch
    counts take a signed partner's type, and a `zeros` with no type is typed by its first accumulation.
  - The conv family, `krn.lib.convolution.Conv`, behind 27 folders: L1_063 at mid 35.0 ms (MLX 17; the IL's addressing
    is the gap).
  - The M4 Pro gate: static clean; device-free 236 pass; the 311 typing, group, ein and library device tests pass;
    every leaderboard krn version at small, 331 correct and none failing (7 refused by name as unsupported on
    apple_m4, 2 timed without a check, 3 skipped).
  - The RTX 5080: 226 of the 227 examples pass (1 skipped); 310 of the 311 device tests pass, and the one that failed
    (the sparse product's refusal named its dtypes by their repr) passes after its fix, with its two files rerun.
  - The IL path takes 98.6% of the leaderboard's builds and 96% of the device tests'.
- **The board** ([#board-runs](05-profiling/board-campaigns.md#board-runs), 2026-11-28 01:40 JST): the Mac's parts 1
  and 2 done and part 3 running; silo and pedro-cvlab part 1 done and part 2 running; crimson's part 1 running. silo's
  part 2 shared its card with this session's test runs from about 23:20 to 01:40 JST, so its sittings of that window
  are re-timed or left out before the BEST report (#board-open).
- **Against the competitors**, until the board's BEST report: kbench mid on the M4 Pro, 2026-11-26, median 1.33x over
  33 folder-dtype pairs, 7 within 1.10x and 5 faster ([history.md](history.md)).
- **Open**, in order:
  1. The board's BEST report, once the parts land.
  2. The 0.0.2 release: the copy into the tree, the Mac gate, GitHub's gate, then the commit, the version and the
     push, with the owner's word.
  3. The conv line onto 0.0.2.
  4. The IL for the eight fallback forms, then the fallback and its printers deleted.
  5. The family batches ([#family-batches](20-foundation-kernels/family-batches.md)), whose own open items are there.
  6. The token levers measured on 2026-11-28 (src 1.65M tokens): prose is 25% to 36% of the source; the SciPy-like
     special functions are about 85k to 120k tokens; generated tables written as Python about 30k.

The benchmarking and the leaderboard are tracked in [05-profiling/board-campaigns.md](05-profiling/board-campaigns.md)
(#board-campaigns, owner 2026-11-27: every folder at fp32, fp16, fp8 and fp4 on every owned device). The leaderboard
lives in `tests/bench/` with every competitor's code (owner, 2026-11-27; `examples/kernelbench` before, which the
dated entries name). The owner's decisions of 2026-11-26 and 2026-11-27 are recorded in CONTRIBUTING and AGENTS.

## Scientific library and geometry plan · 2026-11-10

Track [upstream coverage, statistics and integer lattices](08-numeric-formats/library-coverage.md) by operation and tested signature. [Lie groups and manifold algebra](11-solvers/manifold-algebra.md) starts with orthogonal matrix actions, then separates frame, subspace and flag geometry. Both tracks specify sparse storage and mixed-precision evidence. Namespace names are proposals.

## Compression research · 2026-11-10

Local replay of [example 700](../examples/working/700_workloads_multiply_sparse_formats.py) on `apple_m4` agreed with NumPy for CSR, ELL, BSR and dense products on the krn route; forcing the vendor SpMV route produced an explicit refusal. The example warns about float32 subnormal flushing. [Narrow codecs](../src/krn/quantization.py) exist, [example 640](../examples/planned/640_dense_multiply_block_scaled_nvfp4.md) remains planned, and [example 625](../examples/working/625_dense_halve_the_lower_triangle_of_a_tile.py) runs the Phi operator of the Cholesky adjoint, while the factorization it belongs to is planned as [example 627](../examples/planned/627_dense_factor_and_solve_a_tile.md). These observations cover different operations and targets.

## Where we are going, 2026-11-16

Owner, 2026-11-16, on the four decisions of that day's studies: "I agree to all points ... place these tasks there, you can then start the new compiler work and focus on simplicity and low token count. We need to think how one would implement a new vendor or dialect support in krn, and what kind of apis to look for." The last part is #vendor-kit (`03-compiler/new-vendor.md`). This is the order, and it joins the approved order of #schedule-plan without replacing it.

## State, 2026-11-15: read this first

- **2026-11-17: the surface of `krn.math` planned (#math-surface), and the vendor bugs tracked in one page ([upstream-bugs.md](upstream-bugs.md)).** Owner: functions as general as they can be over ℂ and ℝ with written casts, one `is_` with class flags in place of `isnan` and the like, variants as arguments (a rounding mode, not `add_rd`), no environment variables, `f128` through NVIDIA's compiler, and the set of functions defined, scalar to scalar first. [math-surface.md](01-language/math-surface.md) holds the set, the rules, the arguments and steps S1 to S9; 5 decisions wait there.

## State, 2026-11-13 (evening)

The sections below this one are dated history and several are stale (the `State, 2026-11-11` and `State, 2026-11-09` sections say "Apple GPU and NVIDIA only" and "the CPU device is deleted"; the CPU is a device again).

## Acceptance of M0 to M2 to 80 percent, 2026-11-13 (owner goal)

Owner decisions of 2026-11-13 (later), which replace the plan below where they differ:
1. **Acceptance rule.** An item is accepted when 2 or 3 working examples use it and pass correctly (the example asserts on the result or the expected refusal). Per-item integration tests are no longer the route; the 41 integration files the pass-2 lanes added are kept as extra evidence until the test folders are reorganized.
2. **Test folders.** To be reorganized to be simpler, with one sub folder per example.
3. **Returned arrays in graphs** (#return-graphs): keep the code. A returned array inside a graph is accepted and replays correctly; the earlier rejection decision is withdrawn.
4. **Strided host arrays:** follow the recommendation: positive-strided views are accepted, the copy is documented, and the roadmap items that demand a refusal are rewritten to that behavior.

## Foundation kernels, 2026-11-13 (owner direction)

Six operations are krn's first target for compilation time, execution time and memory optimization: a cuBLAS-level matmul (following the Tilus tutorials), FA1, FA2, FA3, FA4 and jagged attention (following PyTorch's TLX jagged attention). They have their own milestone, [M20 Foundation kernels](20-foundation-kernels/foundation-kernels.md) (#m-foundation-kernels), with one measurement protocol, a ladder per kernel and a table of what each device can run. It sits next to priority 1 below: the examples must work first, and these six are the workload that drives the compiler and runtime performance work. FA3 and FA4 execute on Hopper and Blackwell only in an owner-approved rented campaign with a spend cap. In the same message the owner chose NPU as the name of the Apple Neural Engine in krn (class `NPU`, module `krn.lang.apple.npu`), and the plan for CPU, GPU and NPU placement, shared allocation and split dispatch is in [Apple](15-backends-bindings/apple.md) (#apple-npu, #apple-shared-alloc, #apple-npu-route, #apple-split).

## Priorities, 2026-11-12 (owner direction, in order)

Note, 2026-11-13: the later line "speed of krn is not the focus now" still holds except for the six foundation kernels of M20, and priority 1's "every example works" now means on both Mac devices and, when the cards are back, on each card.

## Progress of milestones 0 to 4, 2026-11-12

Triage of all 209 open and blocked items against the code, with an independent second reader ([the triage page](00-baseline/triage-2026-11-12.md)). "Built" counts `[x]` and `[~]`; "accepted" counts `[x]`; "weighted" counts a `[~]` item at the share its sample was found really built (an estimate, plus or minus ten points). No milestone review is accepted.

## State, 2026-11-11

Apple GPU and NVIDIA only. Baselines on the M4 Pro: krn-hardware 395 passed, 0 failed, 79 skipped (CUDA), 1 xfailed after the unit tests were removed (597 before; 71 test functions and their parametrized cases are gone); krn-test 85; ruff and format clean; ty 1 and pyrefly 0 (from 142 and 141 the same day; the one left is a ty overload bug on `where` with Tile arms, example 130, being reduced for an upstream report); 76 working examples exit 0, and the IR of every one is snapshotted per batch (`/tmp/krn/tools/ir_snapshot.py`, AIR and NVVM text for sm_120a). `krn-hardware` does not run the examples on the Mac: the IR record's exit codes are the only per-example check there. NVIDIA card round 4 (2026-11-11, pedro-cvlab RTX 4090 sm_89 and crimson RTX 3090 sm_86, GPU 1): suite 674 passed, 2 skipped, 0 failed, 0 sticky faults on each card; 76 of 76 examples exit 0; the debugger, profiler and sanitizer tests and examples 820, 905, 910, 920, 925 and 930 pass; the NVIDIA `redux.sync` row of `warp.sum` ran on hardware for the first time. silo (RTX 5080, sm_120a) ran the same round later that day: suite 674 passed, 2 skipped, 0 failed, 0 sticky faults; 76 of 76 examples exit 0. Pre-commit gate: `krn-fast` (ruff, format, ty, pyrefly, about 7 s) runs from `.githooks/pre-commit`; the Stop-hook gate follows when ty and pyrefly reach zero.

## State, 2026-11-09

The manager rewrites this section after every lane, so it always answers "what works, what runs now, what comes next". Decisions are in `CONTRIBUTING.md` and roadmap/01-language/math-semantics.md; the dev log is in AIZK.

### Works and verified

| Area | What | Evidence |
|---|---|---|
| NVIDIA | NVVM route (libNVVM, nvJitLink, cuda.core) | card round C5 on the 5080: 54/54 working examples exit 0, suite 370 passed, 1 failed (fast cos bound, below); C4 on the 5080, 4090 and 3090: 54/54 |
| Apple GPU | AIR route (metal-as, metallib, PyObjC Metal), graph replay (805), device print (900) | `krn-hardware` 318 passed, 0 failed on the M4 Pro; 52 user-run examples exit 0, the other five refused by name |
| Operations | one definition per operation (#op-definitions-migrate): krn.math, krn.fast, reductions and activations carry real bodies, composites or native rows, 0 placeholders | lanes MG17 to MG24 |
| Math | libdevice-style coverage grew by 14 (asin to tanpi), `round_away`, sign of zero kept on Apple, Apple composites (cbrt 0.74, expm1 4.56, log1p 3.53 ULP measured) | lanes MG21, MG24, P1 |

### Running now

- MG25 done. Integers wrap; `checked_*` (add, sub, mul, neg, shl, cast) and `saturating_*` are the explicit forms; `wrapping_*` is removed; integer reductions wrap; `MIN // -1` stays checked.
  - Plain i32 tile `a + b` went from 2.1× to 1.00× of an unchecked operation; `checked_add` stays at 2.15× (#checked-cost).
  - Compat's `runtime_module` miss went from 10 ms to 0.02 ms.
  - Mac gates: krn-hardware 326 passed, 0 failed; ty 138; pyrefly 135; user run 52.
- Running (owner, 2026-11-09: "make the examples work again fully with the new compilation system"):
  - E1: examples 140 and 210 choose f64 by a target fact; 215 is checked against the reproducibility contract;
  - E2: planned 105, 125, 150, 155, 315, 405, 445, 515, 525 and 555 move to working;

### Deferred, in order (owner, 2026-11-09: "wrap things up ... defer other tasks for later using the roadmap")

1. **Shorter operation definitions** (#op-definitions-short): `@Unary`/`@Binary` overloaded-call classes, `Float` and `𝕋.ℝ ℤ ℕ ℂ` (nested unions, `numbers` registration), `nv`/`apple`/`amd`/`intel` names, derived refusal and symbol strings, `raise NotImplementedError` native bodies, `@delegate` removed, `krn/math/` split per family, Greek aliases (`Γ`), direct `from krn.types import ...` in examples.
2. **Precision on NVIDIA:** done (tables in #math-precision-metric). Fast cos's bound is measured, and the IEEE docstrings are done. Left: erf and erfc rows on the cards (scipy is now in env krn), and a longer walltime for crimson.
3. **Narrow and block-scaled formats** (#narrow-formats): F1 and F2 are done and verified on the M4 Pro and the NVIDIA cards. Left: F3, the block-scaled matmul (example 640); the gfx942 FNUZ refusal that B2 removed; and `Tile.quantize`/`QTile.dequantize`.

### Evidence reset, 2026-11-08

An audit of all 560 marked items found 186 citing tests or examples that no longer exist (the emulator, the CPU device, the unit tests and the hardware-specific modules were deleted on 2026-11-07 and 2026-11-09; the examples are now flat `examples/NNN_*.py`). 142 marks changed:
- 119 `[x]` became `[~]`: the code probably stands, but its proof is gone; each is re-proved by an integration test or an example on NVIDIA and the Apple GPU, then reviewed back to `[x]`.
- 12 became `[ ]`: CPU work that waits for the CPU backend, Mojo-era Apple items to redo on AIR, and the division-by-zero oracle (now NumPy or Python integers).
- 11 became `[-]` retired: the emulator-as-oracle items, the avx512 test marks, and decisions that only served the deleted CPU device.

# Moved from the front page on 2026-11-21

The state, the lessons and the order of 2026-11-18, and the log of `krn.math` from 2026-11-19 to 2026-11-21,
as the front page held them.

## State, 2026-11-18: read this first

- **Devices.** `apple_m4` and `neon` on the Mac run every day. `sm_89` and `avx2` on pedro-cvlab (RTX 4090) run by rsync and plain ssh from an ad hoc tree, and every math gate since 2026-11-17 ran on those 4 devices. The RTX 5080, the RTX 3090, the GB10 and the A5000 have had no round since 2026-11-14. The lake drive (`/Volumes/PORTABLE`) has not answered since 2026-11-13: no `mb host` or `mb job` verb runs, records stay in `tmp/bench`, and `docs/benchmarks` cannot be regenerated.
- **`krn.math`.** The math table holds 368 functions in 27 number types (the integers, `f16`, `bf16`, `f32`, `f64`, the complex and rational types, and the 7 floats of 8 bits or fewer) on the 4 devices: 20,010 records a machine, 0 disputed, and a gate that measures only the cells a change reached (`measure --changed`). mpmath judges 262 functions over stated domains. Of the number tower, T3 and T4 are accepted, T1, T2, T5 and T6 are built, T7 (host numbers on NumPy) is open. Of the surface, S1, S2, S4, S11, S12, S13 and S14 are built in part, S3 (`overflow` as an argument), S5 (one name a function), S6, S7, S9 and S10 are open, and S8 (`f128`) is set aside by the owner.

## What the last week says

1. **The front moved sideways.** The aim was set on 2026-11-16 with a compiler lane of 9 steps. Since then C1 got its first 2 parts and nothing else in that lane started; the 3 days went to `krn.math`. That work was asked for and it paid: a table that gates every change, exact references, and wrong answers found and fixed on the way (the Apple GPU's `u16` overflow flag, the far tail of `voigt_profile`, `rsqrt` on the CPU, a float32 inside half and narrow functions). But no number of the aim moved, and the 2 compiler modules grew by 1,211 lines.
2. **`krn.math` has no natural end.** "Every function in every type" grows with each type and each function: 9,936 cells a device today. The work needs a stated end, or it keeps the second slot forever. The end proposed below is the table gate green, the 2 steps that rename the public surface (S3 and S5), the half functions built in the type (the owner's clarification of the same evening), and one independent review.

## The order from here

Proposed by the manager on 2026-11-18; it keeps the approved compiler order of 2026-11-16 and reorders the second slot. It stands when the owner agrees.

## The log of krn.math, 2026-11-19 to 2026-11-21

- **2026-11-19: the integer forms are no longer the route of a CPU or of a `bf16` on the Apple GPU** (owner,
  2026-11-18 21:42: no f32 inside a narrower function unless it is measurably faster; it is). `exp` of 4.2 million
  halves on the M4 Pro, median of 25: integer 8.2 to 9.0 ms on the CPU and 11.7 ms on the GPU, through f32 2.3 and
  1.6 ms, through f64 5.0 ms. Through f32 alone an `f16` is one place off at 0 to 6 codes a function. mpmath over
  every code shows no exact result of these functions is nearer than 2**-28.5 of itself to a rounding boundary, so
  f64 settles every code and f32 does not. The route built: the f32 function, and where its result is within 8
  places of a boundary (`core/_half_settled.py`), the f64 function on a CPU or the integer form on the Apple GPU.

## State, 2026-11-21: read this first (moved from the front page on 2026-11-22)

- **Devices.** 6 devices were measured on 2026-11-20 and 2026-11-21: `apple_m4` and `neon` on the Mac, `sm_120a` on silo (RTX 5080), `sm_89` and `avx2` on pedro-cvlab (RTX 4090, i9-13900K), `sm_86` on crimson (RTX 3090, GPU 1). The CPUs of silo and crimson cannot be timed: a launch there takes 2 to 6 ms and moves. The GB10 was not run (another user held its GPU) and the A5000 was not tried. Every host runs by rsync and plain ssh from an ad hoc tree: the lake drive (`/Volumes/PORTABLE`) has not answered since 2026-11-13, so no `mb host` or `mb job` verb runs and records stay in `tmp/bench`.
- **`krn.math`.** 375 names. A function has up to 3 versions for a number type on a device, picked by `method=` (`"native"`, `"precise"`, `"approx"`); a version a type lacks raises `MethodNotImplemented` when the kernel is compiled; a call that names none takes the fastest. 17 functions take the keyword: exp, log, sin, tanh, and cos, tan, asin, acos, atan, sinh, cosh, exp2, expm1, log2, log10, log1p, rsqrt. The rule for a body is the device's own function unless a body of krn's measures faster: 8 bodies or rows written for a GPU or a CPU lost and were removed, and every CPU body of exp, log and sin stayed (1.5 to 5 times faster than libm). The table tool measures the largest error and the speed of each cell (what a function adds to a launch that copies a million elements) on 46 number types, the 19 below a byte for 5 functions only; `f128` is in no table. The site's table holds 30 functions (`krn.dev/data/math/functions.json`, page `results/math.mdx`; the site's build fails before it renders the page, on the compatibility matrix). The ledger gate (`measure --changed`, `bounds.json`) has not run since the versions, so its keys are stale. The plan, the patterns and the list of 30 are in [01-language/math-versions.md](01-language/math-versions.md).

## What the last days say

1. **The front is still sideways.** The compiler lane has not moved since 2026-11-16. 5 days went to `krn.math`, by the owner's direction.
2. **`krn.math` has an end now.** The owner, 2026-11-21: about 30 basic functions working, then the functions that are not one value to one value, and the problems of kernelbench. 17 of the 30 take `method=`, and 7 need no keyword.
3. **The measurement changed what is believed.** Bodies written on the timings of 2026-11-19 were 3 to 5 times slower than the vendor's function once a cell was timed beside a copy, with no cache flush and with the device held at its working clock. A speed claim written before 2026-11-20 holds only if the table repeats it.
4. **Built is further ahead of accepted.** No review of any math work, and 172 files uncommitted for 3 days: the largest risk on the page.

## The order from here

Proposed by the manager on 2026-11-18 and revised on 2026-11-21 for what the owner decided since. Slot 1 is unchanged.

# Moved from the front page on 2026-11-28

The State sections of 2026-11-26, 2026-11-24 and 2026-11-22, and the list of owner questions of 2026-11-21 and
2026-11-22, as the front page held them until 2026-11-28, unchanged but for each heading's note of the move.

## State, 2026-11-26 (moved from the front page on 2026-11-28)

- **The planned stage is built as an intermediate language** (owner, 2026-11-26; [#ir-levels](03-compiler/ir-levels.md#ir-levels-state)).
  `krn._internals.il` holds the IL: single-assignment values in structured regions whose loops carry a level (grid,
  block, group, a thread's elements, serial), verifiers per stage, a text printer and parser, and a host evaluator.
  Today's capture feeds it through a bridge; passes (constants, pairs, chunks, matrix, tiles, collectives) plan it;
  legalization rows turn it into vendor nodes for NV, Apple and the CPU, and a printer spells NVVM, AIR and HOST. A
  kernel the IL cannot take yet falls back to today's path by name, and `explain()` names the path. It lives in the copy

## State, 2026-11-24 (moved from the front page on 2026-11-28)

- **The protocol is fixed counts** (owner, 2026-11-24; [#bench-warm](05-profiling/benchmarks.md)). Every version gets
  the same warm-up (25 calls, at least 0.25 s), 50 steady batches of about 1 ms, 20 settle calls and 30 isolated calls.
  A version's body, compile included, is bounded at 10 s and its timed series at 3 s; a watchdog ends a process stuck
  in native code. A campaign's unrecorded first round lifts the compile bound once, so autotuners fill their caches.
- **Every competitor was reworked to its best** (2026-11-23, three lanes, each rerun independently before acceptance):
  split rows for layernorm everywhere, row-sized blocks for short rows, 128-bit tiled copies in CuTe, CUB-style warp

## State, 2026-11-22 (moved from the front page on 2026-11-28)

- **The benchmark front.** Five problems of `examples/kernelbench` run at four number types in the harness: L1_023_softmax, L1_040_layernorm, L1_001_square_matmul, L1_026_gelu and L1_089_cumsum, at `f32`, `bf16`, `f8e4m3fn` and `f4e2m1fn`. Each folder's `common.toml` has a `[types]` table, and kbench rounds the inputs to each type and checks within one spacing of it. Every competitor runs at its best version at every type:
  - Helion and helion_autotune were added at the narrow types.
  - The Triton layernorm is a split-row kernel taking 0.245 ms at fp4. The tutorial kernel it replaced took 2.09.
  - Triton's gelu fp4 counts its midpoint compares on the float pipe.
  - An arithmetic fp4 codec for torch was tried and reverted: no gain under compile, and eager was 3 to 5 times slower.

## Waiting on the owner, 2026-11-21 and 2026-11-22 (moved on 2026-11-28)

*2026-11-22, answered:* the front of the order (W0 to W7) is approved; the commit of the work of 2026-11-21 and 2026-11-22 is approved; the plain `_krn.py` becomes the only written benchmark version once W5 lands. The general `normalize` (N) was asked for the same day.

# Moved from the front page on 2026-11-30

Each paragraph and item keeps its first sentence; the full text is in git (`git show 2828988:roadmap/README.md`,
and `git show 2828988:roadmap/acceptance.md` for the acceptance plan).

## State, 2026-11-30: read this first

- **2026-11-30, pipelining built** (owner: "let's work on studying these pipelining solutions and building them in krn
  for all devices and dtypes"; tables in [features-behind.md](05-profiling/features-behind.md)).
- **Converted operands** (fp8 stored, float16 computed): the ring holds the stored type, so the copies stay
  asynchronous, and each step converts its own slot (4096 cubed: 1,901 to 1,652 us on the RTX 4090, where 3 stages
  took 3,361 before, and 2,994 to 2,710 on the RTX 5080).
- **What the ring does not reach yet**: types packed below a byte (fp4: the old printer runs the plain loop), a
  float32 product on the fold route (no operand stage), the convolution's tap loop (not a `pipelined` loop), and loops
  of more than one product.
- **Removed with it** (413 lines net): the capture's ring statements (`CopyIssue`, `CopyComplete`, `Consume`,
  `Release`, `RingRead`), which nothing builds now that a staged loop carries only its count; their order checker
  (`compiler/async_order.py`), their bridge cases, and the old printer's ring (`_staged_for`, `open_ring`, the copy
  methods).
- **Strings, later** (owner, 2026-11-30: "we do plan for string support later on, so we can migrate some of cutok
  basic string operations to here").

The lines below are the state of 2026-11-29.

- **2026-11-29, board 6** ([#board-6](05-profiling/board-campaigns.md#board-6)): `main` is 116 commits ahead of
  `origin/main` at `6e5adab`, nothing pushed.
- **The evening's work** (`74bd692`, `ace060a`, `6e5adab`): sources read once (import 10.1 to 3.4 s); runs of 16 bytes
  in one access on NVIDIA; digamma at f32 in one division; partials on the hot launch; the MPS product and MPSGraph
  convolutions, reductions and scans on the Mac; the library contest and the stream's holds bounded.
- **Decided by the owner, 2026-11-29 (night)**: the goals do not change.
- **The night's work** (`519692d`): vendor libraries moved to `krn.lang.<vendor>.<library>` (CONTRIBUTING rule 52);
  `krn.lib.general.General` gives a host function one body a class of device through `.on(condition)`, measured once a
  problem, and the convolution, the product of stacks, the reductions and the scans use it; the convolution's `Tiling`
  struct is gone (a kernel takes tile sizes as ints, and an entry int in a slice extent is keyed as one).
- **Asked by the owner later that night, and what was found** (measured, not guessed):
  - *The Mac's memory alerts.* A stream held every launch's arguments until 256 launches had passed, whatever their
    size: 600 launches into new 16 MiB tensors peaked at 8.6 GiB resident, and 64 MiB tensors would pass the Mac's 24
    GiB.
  - *Triton.* See [#other-backends](03-compiler/pipeline-debugging.md#other-backends): krn's written kernels are
    faster than Triton's in 45 of 92 shared cells on the RTX 5080 and 27 of 50 on the RTX 4090, and behind in 21 and
    13, all in scheduling (products, convolutions, the layer norm).
  - *The old printer.* With the new step dump, the last build of each of the 98 kernel names of the leaderboard at the
    small size on the RTX 5080 took the IL path: none fell back to `_internals/nvvm`'s printer (11,020 lines).
  - *Edge forms.* Of 19 forms a user would write, 9 worked.
  - *What makes sense to continue.* The board says krn's own code generation is level with Triton's where both run,
    and that the losses are a short list of scheduling features.
- **A regression of that day, caught by the whole suite and not by the files each change touched**: since `ace060a`
  `import krn` loaded Metal on the Mac, because the Apple product module imported the Metal backend
  (`test_import_surface`).
- **Built that night**: the step dump (`KRN_DEBUG_KEEP=steps`), with the verifier's findings a step; Nsight Compute as
  data (`nsight.counters`); the stream's byte bound; the `float` parameter; `krn/krn.py/tmp` removed (1.0 GB and
  21,150 files to the lake, the bug reports to [roadmap/upstream/](upstream/), with 5 findings added to
  [upstream-bugs.md](upstream-bugs.md)); `krn.diagnostics` and `profile/bottleneck/core.py` deleted (260 lines no
  code, test, example or document named).
- **Tests after the night's work**: the static gate at each commit; on silo and on the M4 Pro the files each change
  reaches (convolutions, stacks, scans, reductions, vendor products, and every test of a `pipelined` loop), all
  passing; no whole-suite run, and nothing on the RTX 4090.
- **The day's work** (`e8ee1fc` to `29f7e30`): normalization over any run of axes; the leaderboard's families; record
  and replay, steps 1 to 4; the register route of a float product; products of stacks in `lib.matmul`; a proof that
  drops checks a kernel's own guard rules out; struct arguments, phased plans and guarded kernels on the hot launch
  path.
- **`import krn` took about 10 s** on silo and takes 3.4 s after `29f7e30`: the source closure of each registered body
  read and hashed about 365 krn files, 23 ms a time, at import and again at each capture.
- **Tests**: the whole `tests/integration` suite passes on silo (RTX 5080 and CPU) with everything but the last
  MPSGraph trims, and on the M4 Pro at `29f7e30`; after that the Mac ran the files each change touches (launches,
  products, convolutions, reductions, scans), not the whole suite.

The lines below are the state of 2026-11-28, evening.

- **One tree, on `main`, 99 commits ahead of `origin/main`, nothing pushed.**
- **The gate, run once at the end of the day** (owner, 2026-11-28: edit first, checks under 15 seconds while tasks are
  open, everything at once at the end).
  - Static (ruff, format, pyrefly, ty): clean at `b6c5558`.
  - M4 Pro: the device-free tests pass (208); the hardware suite, 2,791 tests, failed 2 (line markers that the comment
    strip removed from `tests/kernels/apple_debug.py`), which pass after the fix; all 192 working examples run.
  - RTX 5080 (silo): 2,622 passed, 70 expected failures, 2 failed (the same marker and the portability expectation),
    which pass in the rerun of the fixed files (`krn-final-fixes-silo`); all 192 working examples run
    (`krn-final-examples-silo`).
  - The leaderboard was not run whole. The versions the day's sharing rewrote were run at small on the M4 Pro: the 43
    Mojo versions of the second pass and all 168 Julia versions pass, but Julia's F4_subnormals_flush, which fails the
    same way before the change (Metal flushes the subnormals the reference keeps).
- **Tokens** (2026-11-28, [token-levers.md](token-levers.md)): `src` 1,381k to 1,264k, `tests/integration` 403k to
  355k, the leaderboard's code 1,188k to 420k in 101 folders (owner, 2026-11-28: "the leaderboard code has to be
  reduced to 500k tokens or less for now"), and 3.6M tokens of generated IR dumps out of git into the lake.
- **No device-free suite** (owner, 2026-11-28: "why do we have device free tests?").
- **Forms that wait for the IL** raise `krn.errors.FormNotImplemented`; their 26 examples sit in `examples/planned`
  and 7 leaderboard versions are removed until their form lands (item 4 below names each).
- **The board** ([#board-runs](05-profiling/board-campaigns.md#board-runs)): crimson and pedro-cvlab still run their
  parts, so nothing else is timed or tested there; silo's parts 3 and 4 were cancelled with the owner's word.
- **Against the competitors**, until the board's BEST report: kbench mid on the M4 Pro, 2026-11-26, median 1.33x over
  33 folder-dtype pairs, 7 within 1.10x and 5 faster ([history.md](history.md)).
- **The owner's tasks of 2026-11-28, in order**: the list is [owner-tasks.md](owner-tasks.md), in full.
- **Open, in order**, after the tasks above:
  1. The forms that wait, on the IL: `tile.reshape`, `tile.pad` and block templates first (item 4).
  2. The board's BEST report, once the parts land.
  3. The family batches ([#family-batches](20-foundation-kernels/family-batches.md)), whose own open items are there.

The benchmarking and the leaderboard are tracked in [05-profiling/board-campaigns.md](05-profiling/board-campaigns.md)
(#board-campaigns, owner 2026-11-27: every folder at fp32, fp16, fp8 and fp4 on every owned device). The leaderboard
lives in `tests/bench/` with every competitor's code (owner, 2026-11-27; `examples/kernelbench` before, which the
dated entries name). The owner's decisions of 2026-11-26 and 2026-11-27 are recorded in CONTRIBUTING and AGENTS.

## What the last days say

1. **At large sizes every best version reaches the card's bandwidth.**
2. **The short kernel is the slow one.** Speed needs a hand schedule that costs 2.2 to 2.7 times the tokens.
3. **The competitors win with compiler features krn lacks.**
4. **Host cost decided whole cells until this week.**
5. **Built is further ahead of accepted than ever,** with 88 files uncommitted.

## The order from here

**Since 2026-11-27, the front is the family batches** (owner, 2026-11-27: "look into more examples we could merge to
make general functions with multiple specializations and work on them in batches"; the IL is merged into the tree's
working copy, uncommitted).
- batch 0, done: Apple direct device loads for the matrix unit, measured and kept off (see the state above);
- batch 1, reduce, in progress (2026-11-27): built in the tree, uncommitted.
- batch 1, reduce: a chain of same-kind reductions becomes one fold over the union of their axes (an IL step; a
  declared reduction's order is the plan's), lowered by tiles over the product of the reduced extents and cut by
  chunks along the first reduced axis; this unblocks `mean_of` at mid (the 7 losses), then the max, min, argmax and
  argmin folders move from hand loops to declared reductions, then `axis=` takes a tuple or None as syntax over the
  same fold, with `var`, `std` and `norm(p)`;
- batch 2, map (about 45 folders: activations, E1 and E2 math, matrix scalar, vector add, grayscale), first a fast
  default `erf` for Apple f32;
- batch 3, normalize, norm, standardize and soften around one statistics module (statistics retrieved as needed);
- batch 4, scan, with the long-row cut; batch 5, pool through block templates on the IL path; batch 6, conv routed
  through the product; batch 7, product structures and the `@` route, then attention as product + soften + product.
- built in the conv copy, 2026-11-27 and 2026-11-28 (see the State): batch 6's conv family, and the casts the compiler
  reads (rule 52).

**The IL steps, of 2026-11-26** (the manager does the work; Haiku agents only as critics, checkers or a parallel
batch, owner 2026-11-26):
1. Window 4 and round 5: the size rule for the family kernels, layer norm accuracy, the matmul bounds fix (done).
2. Window 5 (done, landed): the uniformity rule, the resident-block calibration, the atomic guard.
3. The competitor comparison on the M4 Pro that judges goal 1 (done 2026-11-27 at mid; per dtype, median 1.33x).
4. NVIDIA (the RTX 5080 and 4090) through mainboard, with the copy as the job source (the RTX 5080 ran the conv copy's
   examples and device tests on 2026-11-28; the RTX 4090 not yet).
5. The hand-written matrix-unit calls, and the `@` route choice (library, device library, or krn's own code).
6. The fallbacks: reshape, blocked, try, lane masks, conv, relayout, sub-byte (the census of 2026-11-28 leaves
   `Blocked`, `tile.pad`, `Try`, `FromFragment`, `Relayout`, `Conv`, one `for` form and Apple's warp votes).
7. Retire the old path, merge the copy into the tree (with the owner's word for any commit), README and krn.dev.

The order below, of 2026-11-22 to 2026-11-24, resumes for the kernel rounds once the IL is merged.

Revised by the manager on 2026-11-22, after the owner asked how to study the winning patterns and turn them into
simple, repeatable solutions with minimal code, what to bring from Triton and Helion, and to move from single numbers
to scaling laws.

**Front, in this order** (manager, 2026-11-24: one problem at a time, on one card):
0. **Kernel rounds, four examples at a time** (owner, 2026-11-24; [#kernel-rounds](05-profiling/kernel-rounds.md)):
   all 169 folders now have torch, torch.compile, Triton and Helion
   ([#coverage-program](05-profiling/coverage-program.md), done 2026-11-24), and `mb run kbench run` times chosen
   examples, languages and inputs on chosen hosts and cards.
1. **W0, the scaling ladder in two axes.** Row count by row length by type, every language at its best, first on the
   RTX 4090, then the RTX 5080 and the Apple GPU.
2. **W1, the pattern catalog.** Each winning cell is explained by profile, code diff and an isolated A/B.
3. **W2, one launch plan a signature.** Fold the three memos (`Kernel.recent`, the launcher's repeats, the
   launch-config cache) into one object, with a host target of 3 µs (#launch-argument-block).
   - Built 2026-11-23 (owner: matmul later, the four line and scan problems first):
   - Measured on the RTX 3090 host (Threadripper 3960X), per call with a sync:
   - Built 2026-11-25 (lever 1, [#kernel-rounds](05-profiling/kernel-rounds.md)): the hot launch (`launcher.Hot`,
     `Prepared.pin`, `PinnedCall`) takes a call that repeats the very objects of the last one in the same context with
     one `cuLaunchKernel`; settings scopes entered again keep their snapshot; a graph replay records no marker for a
     plain call.
   - Left:
   - Found under kbench's protocol (2026-11-23):

A rejected row leaves the tally, so the tallies understate krn on those GPUs. Some series start 3 to 10 times slower and settle within the series, which a warm loop does not reproduce.
   - Median tallies after W2, newest krn rows:
   - One treatment for every language (owner, 2026-11-23: "the same treatment for all libs and solutions, including
     ours"):
4. **W3, specialization on facts.** Alignment and divisibility of each argument, and derived constants such as an even
   split, enter the specialization key.
5. **W4, schedule search.** Revised by the owner on 2026-11-26: constants are not tunable, so no `Const` declares a
   candidate; the candidates are launch configuration (tiles, blocks, the chunk count), as decision 7 of CONTRIBUTING
   says.
6. **W5, derived reduction and scan schedules.**
7. **G, the generalized leaderboard** (owner, 2026-11-22).
8. **W6, narrow-type tables generalized.** A pure elementwise chain of one input of 8 bits or fewer folds into one
   table of its result. fp4 decodes by a byte permute of registers, and a pair of fp4 operands reads a 256-entry
   table. fp8 pairs and accumulations convert to f32 as before.
9. **W7, the products on NVIDIA:** tensor-core tiles and staged loads for krn's GEMM (step E).

**Slot 1, the compiler lane:** as on 2026-11-21 (C1 → L2 → C2 → F1 → O1 → L3 and C3 → L4 → O2 to O4, F2 to F4, L5 → a
third dialect), with C2 served by W5 and the specialization work of W3 and W4 counted in it.

**Slot 2, the side lanes:** as on 2026-11-21 ([history.md](history.md)), after the front: the 30 basic functions, the
sweeps, the non-elementwise functions (met by W5), the runtime floor (met by W2), the known defects, then D, E (met by
W7) and F, and roadmap upkeep.


## krn.math after the owner's rules of 2026-11-18: the state of each rule

The rules themselves are in [math-surface.md](01-language/math-surface.md#math-rules-2026-11-18).

*State of rule 1, the same night (uncommitted).*

*State of rules 2 to 4, the same night (uncommitted).*

- **NVIDIA, both half types, 11 functions:** `exp`, `exp2`, `exp10`, `log`, `log2`, `log10`, `sqrt`, `rsqrt`, `sin`,
  `cos`, `tanh` print NVIDIA's own definitions, read from `cuda_fp16.hpp` and `cuda_bf16.hpp` of CUDA 13
  (`_internals/nvvm/nv_half.py` for the ones that are one approximate `f32` instruction with patched operands; `sin`
  and `cos` of an `f16` are the header's reduction and polynomial as kernels, `core/_nv_trig_reduced.py` and
  `core/_nv_sin_cos.py`).
- **No native half function (both CPUs; `bf16` on the Apple GPU): `log`, `log2`, `log10` from first principles too.**
- **No native half function (both CPUs; `bf16` on the Apple GPU): `exp`, `exp2`, `exp10` from first principles.**
- **Against the table** (the owner asked for the comparison), `exp` of 4.2 million values on the M4 Pro, best of 7:
  the table read 1.7 ms, the integer form 8.2 ms for `f16` and 8.9 ms for `bf16` on the CPU; 2.1 ms and 11.9 ms for
  `bf16` on the GPU.

*The log of each round from 2026-11-19 to 2026-11-21 that followed these rules is in [history.md](history.md), moved
there unchanged on 2026-11-21.*

## Answered by the owner, 2026-11-18 (evening)

1. **S5, one name a function: the short names.**
2. **Half precision: the rule was misread.** Asked whether the functions that still refuse a half should get tables
   filled on the host, the owner wrote: "you didn't understand what I said."
3. **Stop and report** was the owner's choice for the session of 2026-11-18; the order below is still a proposal.


## Waiting on the owner, 2026-11-28 (moved on 2026-11-30)


*2026-11-28.*
1. **The 0.0.2 release** once the board ends: the commit and the publish were allowed after the fixes, and the fixes
   are in the copy; the projects repository's commit and the krn.dev site are not yet allowed.
2. **The conv line** (rule 52, the conv family, the cleanup): how it lands after 0.0.2.
3. **The special functions' place**: kept in `krn.math`, moved to a package of their own, or pruned to what the
   leaderboard and the examples call (about 85k to 120k tokens).
4. **The public names nothing calls** (such as `krn.cg.reduce`, `inclusive_scan` and `exclusive_scan`, which mirror
   CUDA's `cg::reduce`): kept or removed.
5. **The rules engine against krn's private tree**: PY-IMPO0002 reports the imports of `krn._internals` that krn's own
   rule allows its public modules, and plans no fix (`packages/mainboard/ISSUES.md`, 2026-11-28).
6. **crimson's root-owned cache** (`sudo rm -rf /home/crimson/.cache/huggingface`, 22 GB), and **the lake drive**,
   which only the owner can reseat or replace.
7. **Two Apple reports to file** with the owner's Apple ID (A6 and A1), as of 2026-11-21 ([history.md](history.md)).


## The acceptance plan of 2026-11-21, paused the same evening


The owner, 2026-11-21: "Let's try to achieve 98% acceptance of the first two milestones."

**Paused the same evening.** The owner put the examples and the benchmarks first ("Forget about the milestones for a
second"), said the lake is away until next week, and put Python 3.15 and 3.16 off.

## Where it stands

Counted from the item headings on 2026-11-21 (retired items left out).

| Milestone | Live items | Accepted | Built, not accepted | Open | Blocked | Needed for 98 per cent |
|---|---|---|---|---|---|---| | 0 Baseline | 81 | 34 | 38 | 4 | 5 | 80 accepted: 46 more, at most 1 left | | 1
Language | 292 | 104 | 160 | 24 | 4 | 286 accepted: 182 more, at most 6 left |

So 98 per cent is not reached by reviewing what is built alone: every blocked item and nearly every open one has to be
built, decided, retired or moved to a later milestone.

## The rule of acceptance

Owner, 2026-11-13: an item is accepted when 2 or 3 working examples use it and pass, asserting the result or the
expected refusal.

## Steps

1. **Ground truth.** Every script of `examples/working` (215) run once on the Mac's 2 devices and on a card, since the
   defaults of exp and log changed and the last sweep is of 2026-11-15.
2. **Map.** Each built item to 2 or 3 passing examples with their lines, or to "no example", by feature file, the
   largest first: `language.md` 41, `numerics.md` 40, `errors.md` 24, `evidence.md` 17, then the rest.
3. **Read.** A reader that did not build the item checks each map against the item's contract and the code.
4. **Apply.** The manager writes the verdict line and the glyph, or sends the item back with what failed.
5. **Open items.** Each is built, retired or moved, by the table below.
6. **Blocked items.** Each needs what blocks it, or a decision that changes its scope.
7. **The 2 milestone reviews** are the owner's: run the examples, accept or send back.

## The open and blocked items

| Where | Items | What they are | Proposed | |---|---|---|---| | M0 `examples-0.md` | 4 blocked: clean install, source
identity, evidence handoff, guide and replay | they need the lake and the hosts | the owner reseats the drive, or
their evidence is re-scoped to local records | | M0 `evidence.md` | 1 blocked: reconcile existing reports | the same |
the same | | M0 `dev-tooling.md`, `benchmark-examples.md` | 3 open: library opportunities, a gate for the whole tree,
one example per feature | upkeep | build; one example per feature is step 4 of this plan | | M1 `object-model.md` | 6
open | a research feature with nothing built | move to a later milestone | | M1 `mixed-inputs.md`,
`python-3-15-16-and-typing-tools.md` | 2 open | plans with nothing built | move to a later milestone | | M1
`math-surface.md` | 8 open: S3, S5 to S10 and the feature | the surface of `krn.math`; `method=` did part of it |
triage against the versions work, then build S5 (names) and S7 (no environment variables) | | M1 `number-tower.md` | 2
open: T7 and the feature | host numbers on NumPy | build T7, then the feature closes | | M1 others | 6 open: type
parameters, escape hatch, kernels across notebook cells, fast forms of composed functions, the math coverage
decisions, and 4 blocked: capacity default, reserved modules, the tensor-core GEMM case, partial reductions | mixed |
decide each with the owner |

## What stands between today and 98 per cent

1. **The lake drive.** 5 of M0's 81 items wait on it, and M0 can leave 1 item out.
2. **Scope.** 8 items of M1 belong to features with nothing built.
3. **Readers.** 198 built items to map and read, with rework expected.
4. **A green sweep.** No item can be accepted on an example that does not pass today.

## December 1 and 2 reports archived on 2026-12-04

### Previous state, 2026-12-01

- **Since 2026-11-30, uncommitted** (each waits for the owner's word to commit):
  - board 7 measuring on silo, pedro-cvlab, the M4 Pro and 8 `debug-g` jobs of the GH200 (crimson's disk has 21 GiB
    free, below the 30 GiB an environment build keeps, so it sits out; gold is held by another user)
    ([#board-7](05-profiling/board-campaigns.md#board-7));
  - the IL's `rows` step: a one-block kernel over a matrix whose rows never meet becomes a loop over the rows, and
    `chunks` cuts a scanned row to fit shared memory, so the four `L1_scan` cells build at `kb`
    ([#hopper-mig-essential](15-backends-bindings/hopper.md#hopper-mig-essential));
  - the library's own product generic over operand and result types, so fp8 operands into f32 have a body where
    cuBLASLt declines the shape;
  - `items(x)` in place of `items(x.shape[0], ...)` over every axis of `x`: 1,239 loops rewritten by
    `krn._internals.shortest`, and `tests/conftest.py` refuses the long form ([cleanup](README.md#cleanup));
  - numba-cuda removed (the `_cuda.py` versions are Numba-CUDA-MLIR, `bench` on numpy 2.5), and the workspace's
    dependencies trimmed and upgraded on Python 3.14;
  - board 7 read (2026-12-01): 44% of the RTX 4090's cells, 40% of the RTX 5080's, 38% of the M4 Pro's; the maps
    family on NVIDIA as tiles of 1024 over 256 threads (level with torch), kbench's check in chunks, the library's
    longest tile line per vendor, and one krn version a problem (#cleanup f, done)
    ([#board-7](05-profiling/board-campaigns.md#board-7)).
- **The tree.** One tree, on `main` at `2828988`, 124 commits ahead of `origin/main`, nothing pushed.
  `pyproject.toml` says 0.0.2 while 0.0.1 is the released version, and a push of `main` with a new version
  publishes, so the push waits for the owner.
- **The gates.** The static gate (`krn-fast`: ruff, format, the lint of the examples, pyrefly, ty) runs at every
  commit. The whole `tests/integration` suite (312 files) passes at `2828988` on silo (RTX 5080 and its CPU),
  pedro-cvlab (RTX 4090 and its CPU) and the M4 Pro (GPU and CPU), with about 60 expected failures a machine, each a
  form that waits for the IL. 205 examples work and 21 are planned.
- **The compiler.** Capture (`compiler/capture.py`, 10,097 lines) writes the first IR; the bridge turns it into the
  IL, whose passes (constants, pairs, chunks, matrix, tiles, collectives) plan it; the legal stage is printed for
  NVVM, Metal and the CPU. Every kernel of the leaderboard takes this path. The old printer's entry points are gone
  (`806215d`), and 10,719 lines of `_internals/nvvm` wait for their deletion ([#old-printer](03-compiler/pipeline-debugging.md#old-printer)).
- **The leaderboard** ([board-campaigns.md](05-profiling/board-campaigns.md)). 66 folders in `tests/bench`, timed
  by kbench on three machines at every type a problem names. The aim (owner, 2026-11-30): krn the fastest in 70% of
  the cells of every device ([#board-aim](05-profiling/board-campaigns.md#board-aim)). At board 6 (`5faeb61`,
  2026-11-29) it is the fastest in 142 of 324 cells on the RTX 5080 (44%) and 127 of 332 on the M4 Pro (38%); the
  RTX 4090's count was not taken. Not re-timed since. Against Triton alone, krn's written kernels are faster in 45 of
  92 shared cells on the RTX 5080 and slower in 47, all of them scheduling ([#other-backends](03-compiler/pipeline-debugging.md#other-backends)).
- **Built in the last three days**, each with its measurements on its page:
  - software pipelining: a product's operand stages are a ring filled by asynchronous copies, in the stored type,
    and a loop with no product reads ahead in registers on every device (float16 at 4096 cubed: 2,849 to 1,617 us on
    the RTX 5080, 1,820 to 970 on the RTX 4090; [features-behind.md](05-profiling/features-behind.md));
  - a sweep of a product's schedules on the three machines (4,639 points) and what it changed: a product written in
    fp8, fp6 or fp4 goes through the matrix unit in float16 (431 to 97 us at 1024 cubed on the RTX 5080), AUTO takes
    no ring for a converted operand, and the leaderboard's square product has a `krn_autotune` row
    ([product-schedules.md](05-profiling/product-schedules.md));
  - `pipelined`'s `stages` is a positive count or left out, and left out the compiler chooses (owner, 2026-11-30: "if
    we leave stages as none, it should be auto by default, no? Where stages is positive int or None"); a loop with no
    product reads ahead as many steps as keep 32 KiB in flight on an NVIDIA card and 16 KiB on an Apple GPU, measured
    on the library's softmax and cumsum ([#stages-by-elements](05-profiling/product-schedules.md#stages-by-elements));
  - a study of the Apple GPU without an asynchronous copy, the M5's matrix units and the Neural Engine, which runs a
    float16 product 2.5 times faster than the M4 Pro's GPU at 1024 and 2048 cubed
    ([apple-study.md](15-backends-bindings/apple-study.md));
  - the tools to read the compiler and the card: the IL after each pass (`krn.configure(**{"debug.keep": frozenset({"steps"})})`) and Nsight
    Compute's counters as data, with the stall reasons (`nsight.counters`; [pipeline-debugging.md](03-compiler/pipeline-debugging.md));
  - vendor libraries under `krn.lang.<vendor>.<library>` and one general host function that times its bodies
    (`krn.lib.general.General`; rule 52);
  - a stream's holds bounded by bytes (the Mac's memory alerts), a `float` parameter on every device, `import krn`
    from 10.1 to 3.4 s;
  - record and replay, steps 1 to 4 ([reproducibility.md](05-profiling/reproducibility.md)); the leaderboard's
    families ([leaderboard-pytest.md](05-profiling/leaderboard-pytest.md)); normalization over any run of axes.
- **What the last days say.**
  1. Where both run, krn's code generation is level with Triton's. The losses are a short list of scheduling
     features, not the back end, so there is no Triton or C back end to build.
  2. Every gap closed this week was found with a counter or the kept device code. Two guesses were wrong (an
     autorelease pool for the Mac's memory; registers for a product's stages).
  3. A change to a shared path needs the whole suite and a timing probe of each route it can reroute: three
     regressions of the week were caught only that way.
  4. The short kernel is still the slow one: speed costs a hand schedule of 2.2 to 2.7 times the tokens, which the
     aim does not allow. The scheduling features below are what closes it.
  5. On the Mac the remaining cells are library calls (MPSGraph's 100 us a call, 3-D convolutions) and small
     launches, not kernels.

### December 2 Miyabi and M4 campaign

**The leaderboard on Miyabi-G**: the 12 essential folders ran on a MIG slice (PBS 4339607; what failed is in
   [hopper.md](15-backends-bindings/hopper.md#hopper-mig-essential)) and wait for a whole node (4339592, `debug-g`),
   then the whole board in 8 `debug-g` jobs of about 8 folders. Fixes it found, for every target: a scan along an axis
   of a whole-tensor tile maps its rows across blocks (the four `L1_scan` cells refuse at `kb`), and the library's fp8
   product gets krn's native fp8 kernel as a candidate; the `bench` environment for linux-aarch64
   so the competitors run there (an `mb.lock` change, waiting on the owner); the AI agent queue requested.
   Board 8 (2026-12-02, 16 `debug-g` jobs on a whole GH200, `evidence/bench/board8/gh200-*` in the lake; a direction
   until a BEST campaign): krn correct in 624 cells. The first bench groups failed every Triton, Helion and
   `torch.compile` row: PBS hands a batch job the site's `nvidia/25.9` module, whose `CC=nvc` refuses the gcc flags of
   Triton's launcher build. The rerun (`krn-board8r2-gh200-bench-*`, `gh200-bench-r2`) ran in a `bench` environment that
   carries gcc 15 and sets its own `CC`, which fixed them; since 12-04 a job also unloads the module. With every
   competitor, krn is fastest in 92 of the 187 problem-type cells at the largest size another language ran (49.2%), 67
   more within 1.43 times and 27 behind, against torch, `torch.compile`, Triton and Helion (each also autotuned), CuPy,
   JAX, CUDA, CuTe, nvmath, Pallas, TileLang and NumPy. The widest gaps, all at `kb` but one: the scans (cumsum 9.6
   to 19 times Helion's autotuned kernel across five types, cumprod and the reverse and exclusive cumsum 9.4 times
   Triton), 1-D and 2-D pooling (4.3 to 6.2 times `torch.compile`), fp32 attention at `small` (4.4 times Triton),
   transpose (2.9 times Helion), 3-D pooling (2.7 to 2.8 times torch), the fp64 product (2.0 times torch) and the
   half-precision element-wise functions (expit and erfinv 1.9 to 2.0 times, expm1 and sinh 1.5). In the aarch64
   `bench` environment cuTile and Warp failed every row, and Numba, Taichi and Tilus produced none.
   On the M4 Pro the same day (one kbench session a folder, since one session over every folder outgrew the 26 GB
   Mac and died at 51%; `evidence/bench/board8/m4pro-*` in the lake): krn correct in 555 cells and fastest in 111 of
   320 problem-type cells (34.7%), 103 more within 1.43 times, 75 behind and 31 with no correct krn row, against MLX,
   torch, `torch.compile`, JAX, NumPy, Numba, Warp, Julia and Mojo. The 12-02 count (103 of 289) read the plain median
   and left out the cells krn failed; both counts now take the steady series and every cell, as the board's rule says.
   krn's ten failures are one form: `mean_of` in `L1_loss` (cross entropy, triplet margin) reduces to more than 256
   outputs at `kb`, which the IL refuses on Apple (item 6). Julia's and Mojo's environments lacked pytest-timeout,
   SciPy and (Mojo) pytest and kbench; with those, their eight folders ran on 12-04 at board 8's sizes from that day's
   tree, cells sized by what the 12-02 languages reached (that day's 3 s run bound timed every language out at `kb` on
   both matmuls and cumsum). They take one cell (float32 softmax, Mojo 2% ahead). Of the eight float32 cells krn is
   faster than Julia in four (softmax, gelu, layernorm, sum) and than Mojo in two (layernorm, sum); on the `small`
   float32 matmuls Mojo is 7 to 8 times faster than krn, Julia 14 to 17 and NumPy 24 to 27.
