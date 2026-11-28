# krn.py roadmap: dated history

Every dated section the front page ([README.md](README.md)) held until 2026-11-18, moved here unchanged, newest
first as it stood. A section states what was true on its date: several are stale, and the front page has the
current state. Item ids (`#name`) are stable, so the links from here still resolve in the item files.

## State, 2026-11-28 (morning), as the front page held it until that evening

- **One tree, on `main`, nothing committed** (2026-11-28, after the reboot).
  - The Mac rebooted at 10:22 JST and `/tmp` went with it: the 0.0.2 copy (`/tmp/krn-work`), the conv copy
    (`/tmp/krn-conv`) and the manager's board scripts and logs (`/tmp/krn/il/manager`). silo's mirrors of the two
    copies (`src`, `tests`, `examples`, `pyproject.toml`, about 01:30 JST) survived and are in the lake under
    `krn/krn.py/evidence/working-copies/2026-11-28/`, with the tree as it stood before. Lost: the copies' README,
    CONTRIBUTING, AGENTS, `kbench.toml` and docs edits, and whatever was edited after about 01:30.
  - Owner, 2026-11-28: "we need to stop putting important stuff in tmp or in other folders and use mainboard lake
    from now on." No working copy lives outside the workspace; a snapshot goes `mb data lake ingest
    krn/krn.py/evidence/...`.
  - The conv mirror is the tree now (it is a strict successor of the tree and of the 0.0.2 copy: a three-way
    comparison found no file newer in either). Local `main` points at `math-surface`'s commit (63 ahead of
    `origin/main`, unpushed; a push to `main` with version 0.0.2 publishes, so it waits for the owner).
  - Committed on `main` with the owner's word (2026-11-28: "You can commit now and organize everything so that you
    can point to main"), unpushed: `b43a0ab` the base, `e667474` the math test, `1612a86` the leaderboard by pytest
    alone, `acd84d4` 6 test fixes.
  - Gate on the M4 Pro (2026-11-28): ruff, format, pyrefly and ty clean; the device-free tests pass; the hardware
    suite without the math table, 2,686 tests, failed 11, of which 6 are fixed. The 5 left: the fast exp of a half or
    double is no longer refused (`test_fast_math`), e8m0's smallest scale on a GPU that flushes subnormals
    (`test_narrow_formats`), the default exp against a tight tolerance (`test_operation_forms[exp]`), a 64-bit
    elementwise refusal that no longer raises (`test_tensor_elementwise`), all 4 failing alike on the tree of before
    the conv copy, and a function over `float8_e8m0fnu` through float32 (`test_tabled_types`), new with the conv
    line. The gate's recipe: `--deselect tests/integration/math/test_cells.py` was the old spelling; the suite now
    has no table to leave out.
  - silo (RTX 5080): its board parts 3 and 4 were cancelled with the owner's word, and it runs the same suite and
    every example on the committed base.
- **The owner's tasks of 2026-11-28, in order** ("reorganize the code and ensure that everything is kept simple and
  neat", "I don't want any lost features", "the goal here is to reduce the number of tokens", "ensure that you are
  aware of all the tasks that I've given you"). Marks: `[x]` done, `[~]` in progress, `[ ]` not started.
  1. `[x]` The state on GitHub and PyPI read; `main` holds the work, committed locally.
  2. `[x]` Modules nothing imports deleted (41.7k tokens).
  3. `[x]` The math table replaced by `tests/integration/test_math_functions.py`: the functions read from `krn.math`
     by inspection, the common ones by default, `--math`, `--math-types`, `--math-devices` for the rest; types mx4,
     mx6 and mx8 on vectors of 32-value blocks, and f16, bf16, f32 ("I don't think we need F64 or 128 by now"; "let's
     focus on the ones that have scaling, because only those ones are actually useful in real cases").
  3b. `[ ]` The same types everywhere: the leaderboard's `[types]` and the examples that use a bare f4, f6 or f8
     element move to the block-scaled formats (MXFP4, MXFP6, MXFP8, NVFP4) on vectors sized in whole blocks ("the
     size of the vector should be around the size of the scaling block"). The 4-bit types need no software path:
     "it's fine to let nv4 and other 4 bit types fail in Mac or GPUs that don't support it natively" (native on
     sm_100a, sm_101a and sm_120a).
  4. `[~]` The old printer path out. Done (`806215d`): its entry points (`backend.lower` of the CUDA, Metal and
     CPU backends, the kernel printer's `module`, the forced old path), so a form the IL does not take raises
     `krn.errors.FormNotImplemented`, a `NotImplementedError` that says it comes later; `tests/conftest.py` reports a
     test such a form stops as an expected failure, and 4 exception tests are marked by hand. On the M4 Pro the
     hardware suite then fails only the 5 tests of item 5. The M4 Pro ran every example on the cut tree: 195 of 218
     pass and 23 are stopped by a waiting form, now in `examples/planned` (199 working, 27 planned): `tile.reshape` 6
     (101, 110, 525, 620, 800, 805), block templates 4 (500, 505, 530, 535), exception regions 3 (160, 161, 191),
     a collective under a lane mask 3 (430, 440, 450), a tile a loop carries 2 (520 softmax of long rows, 650 flash
     attention), an element packed below a byte 2 (196, 197), `Conv` 1 (510), `Relayout` 1 (570), a tile held in
     registers and read elsewhere 1 (655 online attention). silo's RTX 5080 ran the same tree (`806215d`): 2,616
     passed, 70 expected failures, 35 failed, of which 26 are examples (the 23 above less 620, which the card runs,
     plus 4 of its own, now planned too: 645 `async_copy`, 910 `breakpoint()`, and the notebooks 115 and 900 with a
     tile form and `print`) and 9 are the tests of item 5. The leaderboard's krn versions ran at small on the cut
     tree (152 of 169 folders have a correct krn row on the M4 Pro): 7 version files a waiting form stops are removed
     ("you can remove the things that are not implemented from the benchmark") and return with their form: `tile.pad`
     6 (the 5 depthwise convolutions L1_082 to L1_086 and the library softmax of L1_023) and a vote under a lane mask
     1 (C1_partial_votes). So the forms to build first are `tile.reshape`, `tile.pad` and block templates. Open, in
     order: (b) silo's gate of this tree (jobs `krn-cut-suite-silo`,
     `krn-cut-examples-silo`); (c) the printers' code nothing runs any more deleted by the coverage of both gates
     (about 75k tokens of `_internals/nvvm`; a prune by names was tried and removes what is still used); (d) each
     waiting form built on the IL, a task of its own under milestone 3, in this order by builds on the M4 Pro (92 of
     2,897 before the cut): exception regions (`Try`, 30), block templates (`Blocked`, 16, pooling), `tile.reshape`
     (12, matvec and vecmat), cache hints (8), an element packed below a byte (6), a collective under a run-time
     lane mask (5), a block-scope atomic (4), a constant in a tile (4), `print` in a kernel (3), `async_copy` (2), a
     complex lane exchange (2).
  5. `[~]` The hardware tests that failed (5 on the M4 Pro, 9 on silo's RTX 5080, 4 shared). All 10 are edited and
     the 5 of the M4 Pro pass there; the RTX 5080 run of the fixes was cancelled before it ended (owner, 2026-11-28:
     no whole-suite runs between edits), so its 4 own tests are unverified on the card. Causes: `ml_dtypes` 0.7 rounds
     a float32 subnormal to the nearest E8M0 scale and krn kept the old rule (encoder fixed); the approximate `j0`
     and `j1` of the Apple GPU added the phase to x and lost it from 2**24 up, wrong signs included (phase expanded,
     `rsqrt` for the amplitude; `j0` costs 6.0 to 7.3 ms for 2**26 values); 4 tests asserted a contract that changed
     (an integer `exp` returns an integer, a half `fast.exp` computes through f32, `exp` runs its fastest version);
     4 tests held tables keyed by the Mac's devices (now read from the device), one of which asserted the graph
     allocation of a tensor made outside the capture.
  6. `[~]` Comments out of the code: only `TODO` and `FIXME` comments stay (and tool directives such as `# noqa`);
     no module docstrings; docstrings on functions and classes only, and short. Done (`631289b`): every comment and
     module docstring out of `src` (651 files, 118k tokens). Open: the same in `tests` and `examples` (an example's
     header is read by a test, and some tests assert line numbers), and the function and class docstrings shortened
     (378k tokens before the strip).
  7. `[~]` Shorter names, close to PyTorch, CUDA and NumPy. Done: `polyval` is `poly` and `chebval` is `cheb`
     (120 uses in 40 files). Open: `async_copy` becomes `copy` when its form lands in the IL, since capture reads
     the dotted name a kernel writes and the form is refused today, so the new spelling could not be run.
  7b. `[x]` Conditionals as Python writes them (owner, 2026-11-28: "is there a way to replace math.where for
     inline ternary if else"). `x if c else y` compiles to the same select on scalars and tiles, and a tile ternary
     now takes arms that hold statements, as `where` does. 793 `where` calls of `krn.math` are ternaries; 248 stay,
     each with a literal arm: `0.0 if c else x` is `float | F` to pyrefly and ty, while `where` gives the literal
     the other arm's type. The rule: a ternary when both arms are values, `where` when an arm is a literal.
     `j0` and `j1` are the model of a cleaned function: named constants with their origin in the docstring that
     uses them, one kernel a form, and each form computed only where it applies (2.4 times faster on the M4 Pro's
     CPU, 286 to 118 ms for 2**22 values; the same on its GPU).
  8. `[~]` Fewer tokens by structure, measured and ordered in [token-levers.md](token-levers.md) (the leaderboard's
     versions 1,188k, the roadmap 736k, the special functions 160k, `capture.py` 150k). First notes: imports (80k, 31k of them in `krn.math`), `compiler/capture.py` (one file of
     about 9,700 lines), third-party libraries in place of our code (Hypothesis and pytest plugins in the tests
     first).
  9. `[~]` The leaderboard ([#leaderboard-pytest](05-profiling/leaderboard-pytest.md)). Done: pytest alone, the
     harness from 121k tokens to 54k; items selected by marks and built by `pytest_generate_tests` with a `cell`
     fixture. Open: the environments installed from `tests/bench/harness` and
     `packages/kbench` removed; the folders under topics; the 6 narrow types; first-call and warm-up times kept
     beside the run time, each measured several times; a Bayesian comparison with plots (PyMC or a small library,
     outside the harness); easy to point at a new host or a new type through mainboard.
  10. `[ ]` The history of the leaderboard: small files (one a release or a round, medians only) that the site
      downloads and parses, in the repository if they stay small, else a data branch; a page of the tool's
      evolution.
  11. `[~]` The PORTABLE drive holds the lake only. The owner confirmed that everything but `mainboard-lake` goes
      (the replica included); the ten folders sit in `/Volumes/PORTABLE/trash` (owner: "move the things to be
      deleted from portable to a trash folder for now"), which the owner empties. The mainboard skill and the workspace's AGENTS.md no longer name a replica there.
  12. `[~]` The roadmap itself: tightened to 155k tokens (above). Open: milestones broken down and reordered so
      nothing to do is lost; this list moves there.
  13. `[ ]` Push `main` once the gates pass, without publishing: the version stays at the released 0.0.1 until the
      owner names the deliverable of the next release.
  14. `[ ]` Later: a second NVIDIA backend that writes CUDA-Python source beside the NVVM one; types read from a
      checker (pyrefly or ty) where the compiler now needs casts.
  15. `[ ]` One suite: `tests/bench`, `tests/integration` and `examples` merged into a single thing with about the
      same coverage ("the benchmark is also testing the code"): a problem is at once the example a user reads, the
      check against a reference on every device and the timed row against the competitors. What they share goes
      under one `common/` folder, and third-party libraries replace our own helpers where they can.
  16. `[ ]` The special functions stay, merged where a family is one general function with parameters that
      specialize into the named ones (the Bessel functions by kind and order, the orthogonal polynomials by family,
      the distributions by family).
  17. `[ ]` A study of the code base in depth for what else simplifies, aimed at backends: CUDA-Python and the other
      compilers should plug in with little code (the IL's legal stage as the one input of a backend).
- **Working in the 0.0.2 copy** (2026-11-28): ruff, format, pyrefly and ty clean; the device-free tests pass.
  - The two leaderboard failures are correct at every type on the M4 Pro. N2_rounding_modes was a krn bug: Metal's
    round gives +0 for a negative x that rounds to zero, so Apple's `round_away` takes the composite. E2_erfinv's fp8
    was a convention: krn saturates as NVIDIA's `cvt.rn.satfinite` does, the reference rounds infinity to NaN, and
    kbench now takes either for an infinite reference in a format with no infinity (both are OCP conversions).
  - On the RTX 5080 (silo) the ten examples that failed there pass, and the sparse product tests pass (44).
- **Working in the conv copy** (2026-11-28):
  - Casts the compiler reads (rule 52, [#inferred-casts](20-foundation-kernels/family-batches.md#inferred-casts)):
    a literal local takes the type of its first typed value or its first typed use (a re-capture), integers meet floats
    by C's arithmetic conversions (a conditional's arms included), a store converts where no value is lost, launch
    counts take a signed partner's type, and a `zeros` with no type is typed by its first accumulation. Written casts
    against the 0.0.2 copy: leaderboard 223 to 4, library 75 to 40, examples 182 to 95; what is left changes a value
    (a truncation, a stated compute precision, a declared rounding). The checkers read the same model from the stubs.
  - The conv family, `krn.lib.convolution.Conv`, behind 27 folders: L1_063 at mid 35.0 ms (MLX 17; the IL's
    addressing is the gap). The leaderboard's krn versions, as kbench measures them: 23,915 tokens to 16,881.
  - The M4 Pro gate: static clean; device-free 236 pass; the 311 typing, group, ein and library device tests pass;
    every leaderboard krn version at small, 331 correct and none failing (7 refused by name as unsupported on
    apple_m4, 2 timed without a check, 3 skipped).
  - The RTX 5080: 226 of the 227 examples pass (1 skipped); 310 of the 311 device tests pass, and the one that failed
    (the sparse product's refusal named its dtypes by their repr) passes after its fix, with its two files rerun.
  - The IL path takes 98.6% of the leaderboard's builds and 96% of the device tests'. Eight forms still fall back
    (`Blocked`, `tile.pad`, `Try`, `FromFragment`, `Relayout`, `Conv`, one `for` form, Apple's warp votes); the lines
    that run only on the fallback sit in modules of about 66k tokens (`nvvm/tiles.py` alone 31k).
- **The board** ([#board-runs](05-profiling/board-campaigns.md#board-runs), 2026-11-28 01:40 JST): the Mac's parts 1
  and 2 done and part 3 running; silo and pedro-cvlab part 1 done and part 2 running; crimson's part 1 running. silo's
  part 2 shared its card with this session's test runs from about 23:20 to 01:40 JST, so its sittings of that window
  are re-timed or left out before the BEST report (#board-open).
- **Against the competitors**, until the board's BEST report: kbench mid on the M4 Pro, 2026-11-26, median 1.33x over
  33 folder-dtype pairs, 7 within 1.10x and 5 faster ([history.md](history.md)).
- **Open**, in order:
  1. The board's BEST report, once the parts land.
  2. The 0.0.2 release: the copy into the tree, the Mac gate, GitHub's gate, then the commit, the version and the push,
     with the owner's word.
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
