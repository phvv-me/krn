# krn.py roadmap: dated history

Every dated section the front page ([README.md](README.md)) held until 2026-11-18, moved here unchanged, newest
first as it stood. A section states what was true on its date: several are stale, and the front page has the
current state. Item ids (`#name`) are stable, so the links from here still resolve in the item files.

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
