# krn.py roadmap

krn is a research-friendly typed Python kernel language: make hardware experiments quick to write, compile, inspect and revise while pursuing low-level performance. Pythonic APIs, fast first results and fast edit-to-result cycles are core goals, measured alongside correctness and runtime speed. Build reusable scientific and neural kernels that extend Torch, JAX and other engines; do not replace their model frameworks. The research questions below are hypotheses, never promised outcomes. Dependencies live in pyproject.toml and the parent Mainboard environment; its lake retains raw research and agent records, while krn.dev publishes reviewed guides and aggregates. Use owned hardware first.

**Tightened on 2026-11-28** (owner: "cleanup and tighten roadmap to be less than 200k tokens"; "we should keep the
finished items for reference but we can cleanup descriptions"): 737k tokens to 175k. Every page keeps its headings and
marks, finished items included, the first paragraph of each section and the first line of each marked bullet; the long
descriptions are out. The full text of every page is in git at commit `25b0d25` (`git show 25b0d25:roadmap/<page>`).

The dated sections this page held until 2026-11-18, the log of `krn.math` it held until 2026-11-21, the state and order of 2026-11-21, and the states of 2026-11-22 to 2026-11-26 with the owner questions of those days, are in [history.md](history.md), unchanged. This page holds what is true now: the goals, the state, what the last week says, the order from here, and what waits on the owner.

## Goals

1. **The aim** (owner, 2026-11-16). A kernel written once runs within 1.3 times the best known implementation on the M4 Pro and on one card (#schedule-launch), through one IR in three checked stages (#ir-levels), so that a new vendor is one folder (#vendor-kit). Simplicity and a low token count are part of it: the compiler's modules shrink, and a krn kernel stays the shortest in tokens.
2. **`krn.math` as a measured surface** (owner, 2026-11-16 to 2026-11-18). Every function takes every number type it has a form for, each cell of function, type and device is measured against an exact reference, and a call with no form is a compile error that names the conversion to write (#number-tower, #math-surface).
3. **The standing priorities** (owner, 2026-11-12, in order): every example works on every owned device and is double-checked; the leaderboard and its tables; the test-runner system; the type-system migration; Python 3.15 in January 2027. The 6 foundation kernels of M20 are the workload that drives the performance work.
4. **Release last** (M21). No changelog before 0.1, and no commit, push or release without the owner's word.

## State, 2026-11-30: read this first

- **2026-11-30, pipelining built** (owner: "let's work on studying these pipelining solutions and building them in
  krn for all devices and dtypes"; tables in [features-behind.md](05-profiling/features-behind.md)). Measured first:
  staging a product had never worked. Before 2026-11-29 it was 30% slower than no stages (120 against 92 us, float16,
  1024 cubed) with no asynchronous copy in its device code, three stages or more failed at float32 with AUTO
  included, and my register change of 2026-11-29 had caught product loops by mistake and made them 4 to 11 times
  slower (found with the step dump: their loads were marked `ahead`). Built: the product's operand stages are the
  ring, filled by `cp.async` in the matrix pass. Float16 at 4096 cubed: 2,849 to 1,617 us on the RTX 5080 and 1,820
  to 970 on the RTX 4090; AUTO takes 2 stages, since each stage costs the blocks a multiprocessor holds. With the
  ring the wait on global memory falls from 5.96 to 0.49 stalled warps a cycle and the matrix unit's pipe becomes
  the limit. A loop with no product reads ahead in registers on every device (M4 Pro GPU: 28 to 18 us); a product's
  stages stay tied to asynchronous copies, which only NVIDIA cards have. `nsight.counters` now returns stall
  reasons and registers a thread.
- **Converted operands** (fp8 stored, float16 computed): the ring holds the stored type, so the copies stay
  asynchronous, and each step converts its own slot (4096 cubed: 1,901 to 1,652 us on the RTX 4090, where 3
  stages took 3,361 before, and 2,994 to 2,710 on the RTX 5080). The profiler shows the wait moved from global to shared memory, so the next lever is converting
  while the unit's fragments load.
- **What the ring does not reach yet**: types packed below a byte (fp4: the old printer runs the plain loop), a
  float32 product on the fold route (no operand stage), the convolution's tap loop (not a `pipelined` loop), and
  loops of more than one product. The leaderboard's own product versions convert
  to float32, so no leaderboard cell moves from this alone; M1's does on the Apple GPU, where it was unsupported.
  Whether `pipelined` with no `stages` should mean AUTO is for the owner: AUTO won at 6 of 7 tile shapes for
  products and on both GPUs for element loops, and the scans that use `pipelined` are not measured with it.
- **Removed with it** (413 lines net): the capture's ring statements (`CopyIssue`, `CopyComplete`, `Consume`,
  `Release`, `RingRead`), which nothing builds now that a staged loop carries only its count; their order checker
  (`compiler/async_order.py`), their bridge cases, and the old printer's ring (`_staged_for`, `open_ring`, the copy
  methods). The capture IR's grammar is 28. Left for the old printer's removal: `plan_products` in
  `compiler/matrix.py`, whose only caller went with the ring.
- **Strings, later** (owner, 2026-11-30: "we do plan for string support later on, so we can migrate some of cutok
  basic string operations to here"). Not started. `krn.data.strings` and `krn.data.columns` are the start; the
  general string kernels of cutok move here when it begins. References for the layout: Velox's `StringView` (short
  strings inline, a prefix for comparisons) and cuDF's string columns. Velox itself is a C++ query engine, not a
  dependency.

The lines below are the state of 2026-11-29.

- **2026-11-29, board 6** ([#board-6](05-profiling/board-campaigns.md#board-6)): `main` is 116 commits ahead of
  `origin/main` at `6e5adab`, nothing pushed. The leaderboard has 63 folders (105 before) and ran on three machines
  at every type a problem names. krn is within 70% of the fastest other version in **312 of 324 cells on the RTX
  5080, 210 of 211 on the RTX 4090 and 267 of 332 on the M4 Pro** (309, 207 and 198 at `29f7e30`). The session's
  goal, 70% in every cell, is not met. On the cards 13 cells are left: 8 forward convolutions behind Triton's
  implicit GEMM, the cross entropy at two half types, R1's two scans, M1's staged ring, and the cluster problem
  that sm_89 cannot run. On the Mac 65 are left: 18 convolutions (3-D through MPSGraph, 2x to 3x behind MLX, and
  the smallest, which pay MPSGraph's 100 us a call), 11 normalizations (the long rows time out in krn's own Metal
  kernels; the small ones are launches of 25 to 35 us, as MLX's are, against torch's 4 to 10), 6 poolings (no
  library call), 4 scans (1.5x behind MLX), positions, 2 products (bfloat16, which MPS has not, and one tall
  shape), a few small launches, and 7 that need hardware the Apple GPU lacks.
- **The evening's work** (`74bd692`, `ace060a`, `6e5adab`): sources read once (import 10.1 to 3.4 s); runs of 16
  bytes in one access on NVIDIA; digamma at f32 in one division; partials on the hot launch; the MPS product and
  MPSGraph convolutions, reductions and scans on the Mac; the library contest and the stream's holds bounded. The
  board entry names each with its measurement.
- **Decided by the owner, 2026-11-29 (night)**: the goals do not change. "The point here is going to be to write a
  bunch of kernels quickly and easily directly in python, run them on heterogeneous devices and be able to port it
  anywhere easily. Just like there is kotlin or flutter for multi app development, krn wants to be that tool." krn is
  under 2 weeks old and has a year or more of work ahead; a regression during development is expected and the
  leaderboard is what catches it. The manager's earlier proposal to narrow krn to one claim is withdrawn. What
  follows from the decision: the features krn lacks against MLX and CUDA are listed, 42 of them with their cells,
  in [features-behind.md](05-profiling/features-behind.md), and are built in that page's order; a cause enters the
  roadmap only after a profiler or the kept device code showed it (the `krn` skill, rules 22 to 24).
- **The night's work** (`519692d`): vendor libraries moved to `krn.lang.<vendor>.<library>` (CONTRIBUTING rule 52);
  `krn.lib.general.General` gives a host function one body a class of device through `.on(condition)`, measured
  once a problem, and the convolution, the product of stacks, the reductions and the scans use it; the convolution's
  `Tiling` struct is gone (a kernel takes tile sizes as ints, and an entry int in a slice extent is keyed as one).
  Then the first item of the features page, with the profiler first: M1's three-stage ring held no asynchronous
  copy (a load, a store to shared memory, a barrier and a load back each step, read in the kept PTX), so a staged
  loop whose tiles feed no product now keeps them in each thread's registers and loads a pass's tiles before it reads
  any. On the RTX 5080 the timed call went from 26.4 to 8.4 us (torch: 4.1), and 8 steps a pass reach 4.5. Nsight
  Compute then showed what is still open: 21 warp cycles an instruction at 2 to 4 steps against 11 to 14 at 8, 96 of
  a block's 128 threads running the loop for nothing, and a bounds branch on every load. The board is not re-timed:
  the cell counts above are those of `5faeb61`.
- **Asked by the owner later that night, and what was found** (measured, not guessed):
  - *The Mac's memory alerts.* A stream held every launch's arguments until 256 launches had passed, whatever their
    size: 600 launches into new 16 MiB tensors peaked at 8.6 GiB resident, and 64 MiB tensors would pass the Mac's
    24 GiB. Each device now counts the bytes it allocates and a stream's marker is due after 256 MiB of them: 0.9 GiB
    at 16 MiB a tensor and 1.1 GiB at 64 MiB, flat. An autorelease pool a call, my first guess, changed nothing.
  - *Triton.* See [#other-backends](03-compiler/pipeline-debugging.md#other-backends): krn's written kernels are
    faster than Triton's in 45 of 92 shared cells on the RTX 5080 and 27 of 50 on the RTX 4090, and behind in 21 and
    13, all in scheduling (products, convolutions, the layer norm). CUDA C compiles through NVVM, so it cannot beat
    it. No Triton back end; its pipeliner's structure is what to port.
  - *The old printer.* With the new step dump, the last build of each of the 98 kernel names of the leaderboard at
    the small size on the RTX 5080 took the IL path: none fell back to `_internals/nvvm`'s printer (11,020 lines).
    The tests and the examples are not counted yet, and a name's earlier builds are overwritten, so the next step
    is a counter a build, then the deletion of `backend.lower` and what only it reaches.
  - *Edge forms.* Of 19 forms a user would write, 9 worked. A plain `float` parameter failed in the verifier on
    every device (fixed: a double, or a float32 on an Apple GPU). Still refused, each a small piece of work:
    `out[:] = x * 2.0` (a returned `x * 2.0` works), `sum(x)` of a tensor, `for i, value in enumerate(x)`, a
    `tuple[int, int]` parameter, and a strided or reversed view made on the host. One more from the leaderboard at the
    small size: `lib.matmul` of two fp8 matrices into float32 has no candidate there (cuBLASLt has no algorithm for
    the shape and krn's own kernel takes one type), which the board never showed because it judges the largest size. Already inferred and unused by
    krn's own code: `items(x)` for `items(x.shape[0])` (38 places in the library and the leaderboard), a tile
    kernel's launch (6 leaderboard files still pass `launch=Tiles(...)`), `zeros(8, 8)` with no type, and kernels
    with no annotations at all.
  - *What makes sense to continue.* The board says krn's own code generation is level with Triton's where both
    run, and that the losses are a short list of scheduling features. So: build the pipeline tools first
    ([pipeline-debugging.md](03-compiler/pipeline-debugging.md), steps 2 to 4), since every remaining gap was found
    by reading device code by hand; then the scheduling features of [features-behind.md](05-profiling/features-behind.md)
    in its order; delete the old printer once counted. What to stop: closing single cells with library calls where
    the written kernel is the question, and any timing explained without a counter.
- **A regression of that day, caught by the whole suite and not by the files each change touched**: since `ace060a`
  `import krn` loaded Metal on the Mac, because the Apple product module imported the Metal backend
  (`test_import_surface`). The Apple library modules now tell a Metal tensor and stream by the device's target
  (`_internals/metal_guards.py`). The whole `tests/integration` suite then passed on silo (RTX 5080 and CPU) and on
  the M4 Pro but for that test, which passes after the fix with the Apple library routes' tests.
- **Built that night**: the step dump (`KRN_DEBUG_KEEP=steps`), with the verifier's findings a step; Nsight Compute
  as data (`nsight.counters`); the stream's byte bound; the `float` parameter; `krn/krn.py/tmp` removed (1.0 GB and
  21,150 files to the lake, the bug reports to [roadmap/upstream/](upstream/), with 5 findings added to
  [upstream-bugs.md](upstream-bugs.md)); `krn.diagnostics` and `profile/bottleneck/core.py` deleted (260 lines no
  code, test, example or document named).
- **Tests after the night's work**: the static gate at each commit; on silo and on the M4 Pro the files each change
  reaches (convolutions, stacks, scans, reductions, vendor products, and every test of a `pipelined` loop), all
  passing; no whole-suite run, and nothing on the RTX 4090.
- **The day's work** (`e8ee1fc` to `29f7e30`): normalization over any run of axes; the leaderboard's families; record
  and replay, steps 1 to 4; the register route of a float product; products of stacks in `lib.matmul`; a proof that
  drops checks a kernel's own guard rules out; struct arguments, phased plans and guarded kernels on the hot launch
  path. Two regressions of the day were caught by the board alone and are fixed in `29f7e30`.
- **`import krn` took about 10 s** on silo and takes 3.4 s after `29f7e30`: the source closure of each registered
  body read and hashed about 365 krn files, 23 ms a time, at import and again at each capture. A file whose inode,
  size and times are those of its last read is no longer read again (`Module.find`; a file younger than 2 s always
  is). A leaderboard session of one problem went from 16.3 to 8.7 s. 3.4 s is still the first thing a new user meets.
- **Tests**: the whole `tests/integration` suite passes on silo (RTX 5080 and CPU) with everything but the last
  MPSGraph trims, and on the M4 Pro at `29f7e30`; after that the Mac ran the files each change touches (launches,
  products, convolutions, reductions, scans), not the whole suite. The Mac's leaderboard rows are of today's trees
  for the folders named in the board entry and of `cedc694` for the rest (the maps, activations and poolings).

The lines below are the state of 2026-11-28, evening.

- **One tree, on `main`, 99 commits ahead of `origin/main`, nothing pushed.** `pyproject.toml` says 0.0.2 and a push
  of `main` with a new version publishes, so the push waits for the version back at 0.0.1 and for the owner to name
  the next release's deliverable. No working copy lives outside the workspace (owner, 2026-11-28: "we need to stop
  putting important stuff in tmp or in other folders and use mainboard lake from now on"): the unpushed commits are
  a bundle in the lake under `krn/krn.py/evidence/working-copies/2026-11-28/`.
- **The gate, run once at the end of the day** (owner, 2026-11-28: edit first, checks under 15 seconds while tasks
  are open, everything at once at the end). The 4 failures it found were all in tests and are fixed in `b6c5558`.
  - Static (ruff, format, pyrefly, ty): clean at `b6c5558`.
  - M4 Pro: the device-free tests pass (208); the hardware suite, 2,791 tests, failed 2 (line markers that the
    comment strip removed from `tests/kernels/apple_debug.py`), which pass after the fix; all 192 working examples
    run.
  - RTX 5080 (silo): 2,622 passed, 70 expected failures, 2 failed (the same marker and the portability
    expectation), which pass in the rerun of the fixed files (`krn-final-fixes-silo`); all 192 working examples
    run (`krn-final-examples-silo`).
  - The leaderboard was not run whole. The versions the day's sharing rewrote were run at small on the M4 Pro: the
    43 Mojo versions of the second pass and all 168 Julia versions pass, but Julia's F4_subnormals_flush, which fails the same way
    before the change (Metal flushes the subnormals the reference keeps). The Triton and Helion versions that
    share modules had static checks only: they run on the NVIDIA cards.
- **Tokens** (2026-11-28, [token-levers.md](token-levers.md)): `src` 1,381k to 1,264k, `tests/integration` 403k to
  355k, the leaderboard's code 1,188k to 420k in 101 folders (owner, 2026-11-28: "the leaderboard code has to be
  reduced to 500k tokens or less for now"), and 3.6M tokens of generated IR dumps out of git into the lake.
- **No device-free suite** (owner, 2026-11-28: "why do we have device free tests?"). What ran without a device is the
  lint of the example files and 2 generated tables, 6k tokens: it is a step of the static gate now (`krn-test` inside
  `krn-fast`, 27 s). 6 of its tests are unit tests of the tuning replay's private class, against rule: they move
  into an example on a device when tuning is next touched.
- **Forms that wait for the IL** raise `krn.errors.FormNotImplemented`; their 26 examples sit in `examples/planned`
  and 7 leaderboard versions are removed until their form lands (item 4 below names each).
- **The board** ([#board-runs](05-profiling/board-campaigns.md#board-runs)): crimson and pedro-cvlab still run their
  parts, so nothing else is timed or tested there; silo's parts 3 and 4 were cancelled with the owner's word.
- **Against the competitors**, until the board's BEST report: kbench mid on the M4 Pro, 2026-11-26, median 1.33x over
  33 folder-dtype pairs, 7 within 1.10x and 5 faster ([history.md](history.md)).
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
  5. `[x]` The hardware tests that failed (5 on the M4 Pro, 9 on silo's RTX 5080, 4 shared). All 10 are edited; the
     evening's full run passes them on both machines but one, the portability expectation, which assumed that only
     a CPU is covered and now reads the device's measured denormal data (`b6c5558`, passing on the card). Causes: `ml_dtypes` 0.7 rounds
     a float32 subnormal to the nearest E8M0 scale and krn kept the old rule (encoder fixed); the approximate `j0`
     and `j1` of the Apple GPU added the phase to x and lost it from 2**24 up, wrong signs included (phase expanded,
     `rsqrt` for the amplitude; `j0` costs 6.0 to 7.3 ms for 2**26 values); 4 tests asserted a contract that changed
     (an integer `exp` returns an integer, a half `fast.exp` computes through f32, `exp` runs its fastest version);
     4 tests held tables keyed by the Mac's devices (now read from the device), one of which asserted the graph
     allocation of a tensor made outside the capture.
  6. `[~]` Comments out of the code: only `TODO` and `FIXME` comments stay (and tool directives such as `# noqa`);
     no module docstrings; docstrings on functions and classes only, and short. Done (`631289b`): every comment and
     module docstring out of `src` (651 files, 118k tokens); the same in `tests/integration`, `properties`, `kernels`
     and `helpers` (54k; `7e14c1a`), where 2 line markers that a test reads back stay as comments; docstrings capped
     at 240 characters by rewriting (77k), `j0` and `j1` excepted, whose docstrings carry the origin of their
     constants. Open: `tests/examples` and `examples` (an example's header is read by a test).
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
  7c. `[~]` One way to write a version (owner, 2026-11-28, decision accepted): the 14 bodies that used `add_row` as
     a decorator are `.on` bodies annotated with their number types (`b6c5558`; the registered rules are the same,
     read from both trees). `.on` takes no reproducibility mode: its one user, the cosine of the Apple GPU,
     registers once for every mode with the same bits. Open: `add_row` stays as a function for the tables of
     `krn.math`, which register one body for a set of number types that no annotation names; and `.on` has two
     container keywords, `scalar=True` (scalars alone) and `tile=` (tiles alone, or scalars and whole tensors),
     used by 3 functions, which become one once it is read how a whole-tensor launch lowers a body that branches.
  8. `[~]` Fewer tokens by structure, measured and ordered in [token-levers.md](token-levers.md) (the leaderboard's
     versions 1,188k, the roadmap 736k, the special functions 160k, `capture.py` 150k). First notes: imports (80k, 31k of them in `krn.math`), `compiler/capture.py` (one file of
     about 9,700 lines), third-party libraries in place of our code (Hypothesis and pytest plugins in the tests
     first).
  9. `[~]` The leaderboard ([#leaderboard-pytest](05-profiling/leaderboard-pytest.md)). Done: pytest alone, the
     harness from 121k tokens to 54k; items selected by marks and built by `pytest_generate_tests` with a `cell`
     fixture; what versions repeat verbatim is shared under `tests/bench/common` (Mojo 373k to 204k tokens in 11
     modules, Triton and Helion 19k in 6, Julia 164k to 82k in 33 files a version includes in place with
     `share("<name>")`), and a version's size still counts what it shares. Then (`1f66df7`, owner 2026-11-28: "we
     don't need to have all alternatives for all examples", "keep only the versions that are directly
     implementable", "generalize things further"): **families** and **one rule for versions**, 918k tokens to 427k.
     A folder can hold a family: `[problems.<name>]` tables override the folder's facts and carry `params`, which
     versions read as `data.params` and the reference takes as keywords; a problem keeps the name it had as a
     folder, so its rows keep their history. 4 families replace 68 folders: the activations (11), the functions E1
     and E2 (29), the convolutions that differ by padding and dilation (21), and the normalizations (7), where
     every kind is (x - center) / (reduce(|x - center| ** p) + eps) ** (1 / p) over a set of axes. A version stays
     when it is a library call or an adaptation of the language's own published code for that operation: the 320
     Mojo and Julia versions we designed are gone (both stay on the 8 folders where every language states a
     source), and so are the Triton and Helion designs of this suite for functions, transposed and depthwise
     convolutions and normalizations, the NumPy convolutions, and MLX's hand-written special functions (MLX's own
     `expm1` fails the tolerance at small, which is its row now). Checked at small: krn on the M4 Pro and the RTX
     5080 (73 rows pass on the card), torch and NumPy on the M4 Pro, MLX in bench-metal, Triton and Helion on the
     card. Open: the next families (matrix products 16
     folders, reductions and pooling 12, losses 7, scans 5); `common.toml` (95k tokens, 939 a folder: provenance
     text and comments); the 8 strided convolution folders with a written krn kernel, which join the family once
     `Conv` takes a stride (a strided tile read, a waiting form; groups already work); the 5 depthwise folders, which have no krn version until `tile.pad`
     lands; scipy in the julia environment; the environments installed from `tests/bench/harness` and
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
  18. `[~]` Reproducibility as record and replay ([#reproducibility](05-profiling/reproducibility.md); owner,
      2026-11-28: "what truly matters in reproducibility is keeping track of accumulation trees only for later
      replay"). The design is written: 3 names (`krn.record`, `krn.replay`, `explain()` naming each reduction's
      tree), a receipt with the setting and the trees and no values, and the mode system (native, repeatable,
      portable, in 55 files, 12 examples and 19 test files) deleted at its step 5. Not started in code but for
      `.on`, which takes no mode.
  19. `[ ]` One normalization (owner, 2026-11-28: "we can merge all kinds of normalization including layer norm and
      rms norm and other kinds of norm"). `krn.la.normalize(x, axes, center=, scale=)` is already the general
      function, and layer, instance, group, Frobenius, L1 and L2 normalization are that one call. Open: lines along
      any axes, not only trailing ones, which RMS over the features and batch normalization need (the leaderboard's
      family refuses those 2 by name for the library call and keeps written kernels for them); then
      `krn.lib.norms`, an older copy as block templates that only a planned example imports, goes.
  20. `[ ]` What the larger open tasks are worth (owner, 2026-11-28: "preparing what is needed for the more complex
      tasks and if they are really needed"):
      - Needed next: the forms that wait on the IL (item 4; 26 examples and 7 leaderboard versions stop on them);
        record and replay (item 18); `normalize` over any axes (item 19); the printer protocol of the backend kit,
        since the IL printer inherits from the old printers and that alone keeps 146k tokens of `_internals/nvvm`.
      - Needed, small: the leaderboard's next families and `common.toml` (item 9); the environments installed from
        `tests/bench/harness`.
      - Not needed now: a second NVIDIA backend on CUDA-Python source (item 14), the leaderboard's history files and
        site page before the board's BEST report (item 10), special-function families beyond Chebyshev (item 16,
        about 7k tokens of near copies), and one suite out of bench, integration and examples (item 15): the family
        mechanism is its first half, and merging the integration tests in adds risk for little until then.
      - For the owner's word, since rules of CONTRIBUTING name them: `krn._internals.round` (the `krn-round` tool of
        worker rounds, 24k tokens inside the package, unused since work is done by one session) and whether
        `krn._internals.compat` (17k, the receipts of test evidence) stays once record and replay has its own
        receipt.
- **Open, in order**, after the tasks above:
  1. The forms that wait, on the IL: `tile.reshape`, `tile.pad` and block templates first (item 4).
  2. The board's BEST report, once the parts land.
  3. The family batches ([#family-batches](20-foundation-kernels/family-batches.md)), whose own open items are there.

  The benchmarking and the leaderboard are tracked in [05-profiling/board-campaigns.md](05-profiling/board-campaigns.md)
  (#board-campaigns, owner 2026-11-27: every folder at fp32, fp16, fp8 and fp4 on every owned device). The leaderboard
  lives in `tests/bench/` with every competitor's code (owner, 2026-11-27; `examples/kernelbench` before, which the
  dated entries name). The owner's decisions of 2026-11-26 and 2026-11-27 are recorded in CONTRIBUTING and AGENTS.

## What the last days say

1. **At large sizes every best version reaches the card's bandwidth.** A single size cannot separate krn from Triton, Helion or torch.compile. The clear wins come from an algorithm the others lacked (split rows with the second pass reversed for L2), and the others can copy one: Triton's layernorm now uses krn's split design. From here the measure is a scaling ladder over row count, row length and type, with the floor (launch cost), the half-rate size and the asymptotic rate of each language.
2. **The short kernel is the slow one.** Speed needs a hand schedule that costs 2.2 to 2.7 times the tokens. That contradicts the aim: a kernel written once, the shortest in tokens, within 1.3 times the best. The fast layernorm (642) is already longer than torch.compile's (605), though shorter than Helion's (828) and Triton's (1,351), while the plain one (296) is half of any of them: the room is in the compiler, not in the syntax.
3. **The competitors win with compiler features krn lacks.** Triton specializes on argument alignment and divisibility, so its vector access needs no run-time check. It drops masks when a size divides evenly (a derived constexpr), and it searches block size and warp count per shape (`autotune`, keyed). Helion makes every schedule decision a configuration dimension (block sizes, reduction loops, indexing, program-id mapping, L2 grouping) and searches them. Neither splits one reduction across blocks by itself: Helion's search never found the split layernorm (1.43 to 1.50 ms at fp4).
4. **Host cost decided whole cells until this week.** It is now level with Triton's C launcher. At the small end of a ladder it decides every cell, so the target is below it.
5. **Built is further ahead of accepted than ever,** with 88 files uncommitted.

## The order from here

**Since 2026-11-27, the front is the family batches** (owner, 2026-11-27: "look into more examples we could merge to
make general functions with multiple specializations and work on them in batches"; the IL is merged into the tree's
working copy, uncommitted). The study of all 171 kbench folders found nine families; each batch builds one family
kernel in `krn.lib` with its varying parts as parameters, moves its examples onto it, and measures it against the
competitors in every dtype, then in tokens (`krn-tokens`, before and after; performance first, tokens second, owner
2026-11-27). Each family lands with its oracle (reference and tolerance) as its contract, the shape Hazy Research's
"Retire the Abstractions" argues lasts once agents write the implementations. Token baseline of 2026-11-27
(`tmp/bench/tokens-20261127T013101Z.json`, krn's kernel tokens over the shortest written-kernel version of each
folder, Triton, Helion, Mojo, Julia, CUDA and the like, libraries left out): scan 0.24, loss 0.43, normalize 0.52,
reduce 0.66, product 0.67, map 0.89, pool 1.47, conv 1.20; conv holds the most tokens (8,264 over 36 folders, about 230
a folder of hand-written windows), so the conv and pool families save the most, as well as being the slowest:
- batch 0, done: Apple direct device loads for the matrix unit, measured and kept off (see the state above);
- batch 1, reduce, in progress (2026-11-27): built in the tree, uncommitted. The pairs pass writes a reduction of a
  reduction of the same kind as one `TileFold` over both axes; tiles lowers a scalar `TileFold` (one `fold` routine
  over the row-major flattening of any axis set, which `TileReduce` now shares); chunks cuts a fold over every axis
  along its first axis. A sum of squares of 4096 x 32768 takes 3.74 ms (64 chunks of 64 rows), exact to 2e-8; 178 rows
  device tests pass. kbench mid: mse, huber, kl_div and hinge run (they all failed): 9.60, 9.88, 4.74, 9.53 ms, 1.9x to
  2.8x the fastest; cross entropy and triplet margin still refuse (a statistic per row inside the term: 4096 outputs
  a thread would hold). Next in the batch: row-local reductions inside a cut (those two), the max, min, argmax and
  argmin folders off their hand loops, then `axis=` as a tuple or None. Sum and mean over a middle dimension (L1_047,
  048, and max, min, argmax, argmin over dimension 1: 14.6 to 16.6 ms, torch 4.9) need a column schedule: today a block
  takes each column and its lanes read rows 16 KB apart; keeping the items loop instead (tried 2026-11-27) put four
  columns on a thread and ran 18.8 ms. The schedule wanted puts the lanes along the contiguous axis and splits the
  reduced axis over the block's simdgroups, combined through shared memory. The plan as written before:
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
- built in the conv copy, 2026-11-27 and 2026-11-28 (see the State): batch 6's conv family, and the casts the
  compiler reads (rule 52).

**The IL steps, of 2026-11-26** (the manager does the work; Haiku agents only as critics, checkers or a parallel
batch, owner 2026-11-26):
1. Window 4 and round 5: the size rule for the family kernels, layer norm accuracy, the matmul bounds fix (done).
2. Window 5 (done, landed): the uniformity rule, the resident-block calibration, the atomic guard.
3. The competitor comparison on the M4 Pro that judges goal 1 (done 2026-11-27 at mid; per dtype, median 1.33x).
4. NVIDIA (the RTX 5080 and 4090) through mainboard, with the copy as the job source (the RTX 5080 ran the conv
   copy's examples and device tests on 2026-11-28; the RTX 4090 not yet).
5. The hand-written matrix-unit calls, and the `@` route choice (library, device library, or krn's own code).
6. The fallbacks: reshape, blocked, try, lane masks, conv, relayout, sub-byte (the census of 2026-11-28 leaves
   `Blocked`, `tile.pad`, `Try`, `FromFragment`, `Relayout`, `Conv`, one `for` form and Apple's warp votes).
7. Retire the old path, merge the copy into the tree (with the owner's word for any commit), README and krn.dev.

The order below, of 2026-11-22 to 2026-11-24, resumes for the kernel rounds once the IL is merged.

Revised by the manager on 2026-11-22, after the owner asked how to study the winning patterns and turn them into simple, repeatable solutions with minimal code, what to bring from Triton and Helion, and to move from single numbers to scaling laws. The plan and its tasks are in [20-foundation-kernels/winning-patterns.md](20-foundation-kernels/winning-patterns.md) (#winning-patterns). Each step states the lines and tokens of the kernels and modules it touches, before and after.

**Front, in this order** (manager, 2026-11-24: one problem at a time, on one card):
0. **Kernel rounds, four examples at a time** (owner, 2026-11-24; [#kernel-rounds](05-profiling/kernel-rounds.md)):
   all 169 folders now have torch, torch.compile, Triton and Helion ([#coverage-program](05-profiling/coverage-program.md),
   done 2026-11-24), and `mb run kbench run` times chosen examples, languages and inputs on chosen hosts and cards. Each
   round makes krn's versions of four folders correct and faster, by the compiler where the cause is general; round 1
   is mean, matrix-vector, conv2d and histogram, where krn times out or runs 147 times Triton. Under the owner's goal of
   100 folders comparable to the fastest (at most 1.10 times it at every type, RTX 4090), the count is 76 of 167
   (2026-11-25), after lever 1, the host launch path: a repeated launch takes 2.44 us against eager torch's 2.35 on
   the RTX 4090's machine, and 3.1 us on the M4 Pro (25 before) against MPS's 1.5, with one open command buffer a
   device. Of the 15 launch-bound folders, 14 are comparable on the RTX 4090, 12 on the RTX 5080 and 9 on the M4 Pro.
   **The campaign under the fixed protocol, RTX 4090 first,** runs on each family once its versions land. A screening round names each cell's contenders, a
   confirmation round of krn's versions, the contenders and the torch A/A twin settles them by BEST (`--select`), on
   about six cells per example. Then krn's losing cells, one at a time, each profiled and fixed before the next,
   starting with the plain `_krn.py` versions (W5).
1. **W0, the scaling ladder in two axes.** Row count by row length by type, every language at its best, first on the RTX 4090, then the RTX 5080 and the Apple GPU. Baseline curves before any design change.
2. **W1, the pattern catalog.** Each winning cell is explained by profile, code diff and an isolated A/B. A pattern that wins in at least two problems becomes a compiler rule or a schedule dimension. It never stays a hand-written trick in an example.
3. **W2, one launch plan a signature.** Fold the three memos (`Kernel.recent`, the launcher's repeats, the launch-config cache) into one object, with a host target of 3 µs (#launch-argument-block).
   - Built 2026-11-23 (owner: matmul later, the four line and scan problems first):
     - **Prepared launches:** `Staged.prepare()` returns a `Prepared` launch (`backends/prepared.py`) that owns its argument slots. A CUDA start writes each tensor's pointer into its slot and the error buffer's address into a failure slot, so the driver's pointer array is never repacked; Metal still re-addresses its dispatch per call.
     - **The memo:** `Kernel.recent` keeps one `Replay` and matches by identity first, then by view and device, so a fresh output costs no re-encoding.
     - **Removed:** the launcher's `again`, `similar` and `follow`.
     - **Host checks:** owned CUDA streams track their own capture state (no driver call per allocation or failing launch); error-buffer headers are written and read through ctypes; numpy dtypes are memoized; device brackets and line tiles (`la.lines.tile._tile`) are kept per shape; partials over numbers compare without their kernel's text.
     - **Compiler:** a modulo by a nonzero constant takes no check; a helper's never-reassigned tile parameter bound to a value with no invalid lane is whole (`Checks.whole`); `la.softmax`'s tile pads with -inf (`tile_softmax`). With these, softmax, gelu and the cumsum row scan carry no error buffer.
   - Measured on the RTX 3090 host (Threadripper 3960X), per call with a sync:
     - softmax 120 to 53 us, layernorm 102 to 87, gelu 60 to 61, cumsum 106 to 77; torch is 12.
     - `kernel[device](...)` 34.5 to 15.6 us per launch, against a 3.2 us `cuLaunchKernel`.
   - Built 2026-11-25 (lever 1, [#kernel-rounds](05-profiling/kernel-rounds.md)): the hot launch (`launcher.Hot`,
     `Prepared.pin`, `PinnedCall`) takes a call that repeats the very objects of the last one in the same context with
     one `cuLaunchKernel`; settings scopes entered again keep their snapshot; a graph replay records no marker for a
     plain call. On the RTX 4090's machine a repeated launch went from 6.07 to 2.44 us, a graph replay from 6.84 to
     2.27, so the 3 us host target is met for repeats. On Metal (2026-11-25) the device's launches append to one open
     command buffer (`CommandBatch`) and repeats are pinned too: 25 to 3.1 us on the M4 Pro.
   - Left:
     - layernorm's empty-mean check needs W3 facts (a line has at least one value);
     - the call layers (matching, stream, keeper, allocation) still cost about 10 us beyond the driver for a call that
       is not a repeat;
     - Metal's dispatch through PyObjC (0.8 to 0.9 us of the 3.1).
   - Found under kbench's protocol (2026-11-23):
     - **Cold host:** each timed sample follows a GPU memset and a blocking context sync, so the host thread sleeps and every call runs cold. krn's library softmax takes about 120 us there against 53 us in a warm loop (RTX 3090 host); torch's short C++ path loses little. So a call's cost is set by how many Python calls and objects it touches.
     - **Rejections:** kbench rejects krn's rows far more often than others' (drift outside 0.97 to 1.03):
       - RTX 5080: krn_library 57 of 68 softmax rows;
       - RTX 4090: 25 of 68;
       - other languages: about 12%.

       A rejected row leaves the tally, so the tallies understate krn on those GPUs. Some series start 3 to 10 times slower and settle within the series, which a warm loop does not reproduce.
   - Median tallies after W2, newest krn rows:
     - RTX 4090: softmax 17 of 68 (15 before), gelu 28 (18), layernorm 34 (29), cumsum 20 (4);
     - RTX 5080: softmax 7 of 61, layernorm 10 of 49, cumsum 1 of 59 (most of its krn rows rejected);
     - M4 Pro: unchanged within one or two cells.
   - One treatment for every language (owner, 2026-11-23: "the same treatment for all libs and solutions, including ours"):
     - **The finding:** krn's rows were timed under a thermal guard whose telemetry thread ran beside the timed calls, while the other languages on the CUDA hosts ran unguarded. Removing it halved krn's library softmax under kbench on the RTX 3090 (1x256: 122 to 63 us).
     - **The guard:** krn's bench host now gives no guard of its own, like kbench's.
     - **The warm-up:** kbench's protocol warms each series in the cycle of its samples (cool, flush, call) after the back-to-back warmup. Drift rejections there fell from 17 to 13 of 68.
     - **The re-run:** campaign r6 times every language again under this protocol on the RTX 4090, the RTX 5080 and the M4 Pro, for softmax, layernorm, gelu and cumsum. Superseded on 2026-11-24 by the fixed-count protocol (step 0); r6's rows are kept in `tmp/bench/campaigns/r6` for the lake.
4. **W3, specialization on facts.** Alignment and divisibility of each argument, and derived constants such as an even split, enter the specialization key. Vector access becomes an IR pass that also reaches reductions and scans. With it, constants are inferred (owner, 2026-11-22: "can't the compiler just understand that this variable was defined and never changed"): an entry parameter that reaches a place needing a constant (a reduction's `axis`, a tile extent) is keyed by its value as a `Const` is, so `Const` stays only as an optional pin. Built so far: a callee's constant parameter that the body never reassigns stays a constant.
5. **W4, schedule search.** Revised by the owner on 2026-11-26: constants are not tunable, so no `Const` declares a candidate; the candidates are launch configuration (tiles, blocks, the chunk count), as decision 7 of CONTRIBUTING says. The rest stands: krn measures them once per device, shape class and type, caches the winner (level 4 of #schedule-levels) and can print it as a pinned configuration (#autotuning).
6. **W5, derived reduction and scan schedules.** The short body of a reduction, scan or normalization compiles to the split, L2-ordered form when rows are few and long, and each short form ([#short-forms](20-foundation-kernels/winning-patterns.md#short-forms)) replaces the scheduled `_krn.py` it matches. This is C2 of slot 1, pulled forward. With it comes **N, `normalize`** (owner, 2026-11-22): one function, `then((by(x) - center) / scale)` over an axis, whose center and scale are statistics declared as monoids, a scale being any distance from the center. It covers the ten normalization problems of kernelbench (softmax, log softmax, batch, instance, group, RMS, Frobenius, L1, L2 and layer norm) and the `soften` of example 293. Its specializations are chosen by the statistic's algebra, by the mapped function, by the shape and by the type (#pattern-normalize).
7. **G, the generalized leaderboard** (owner, 2026-11-22). The kernelbench families are rewritten on their generalized functions (normalize, reduce, scan, map), and the board ranks those. Each function's schedule is an argument chosen among predefined strategies; its default, `AUTO`, reads a table measured on the W0 grid for each device and type, the boundaries being where the winner changes, never a guess (#pattern-decide). Four problems (layernorm, softmax, the sum over a dimension, cumsum) get optimization rounds, each followed by an independent critic, until the fastest choice for every cell is reachable by arguments (#pattern-leaderboard).
8. **W6, narrow-type tables generalized.** A pure elementwise chain of one input of 8 bits or fewer folds into one table of its result. fp4 decodes by a byte permute of registers, and a pair of fp4 operands reads a 256-entry table. fp8 pairs and accumulations convert to f32 as before.
9. **W7, the products on NVIDIA:** tensor-core tiles and staged loads for krn's GEMM (step E).

**Slot 1, the compiler lane:** as on 2026-11-21 (C1 → L2 → C2 → F1 → O1 → L3 and C3 → L4 → O2 to O4, F2 to F4, L5 → a third dialect), with C2 served by W5 and the specialization work of W3 and W4 counted in it.

**Slot 2, the side lanes:** as on 2026-11-21 ([history.md](history.md)), after the front: the 30 basic functions, the sweeps, the non-elementwise functions (met by W5), the runtime floor (met by W2), the known defects, then D, E (met by W7) and F, and roadmap upkeep.

## The owner, 2026-11-18 (late): krn.math is rebuilt on these rules

After reading how `cos` worked ("This is all very wrong"). These come before every item of the order above that
touches `krn.math`, and they replace the half tables and the table rule of the narrow floats described under State.

1. **One function a file.** "We need one function defined per file. Init is only for importing and exporting stuff."
   Each math function is `krn/math/core/<name>.py`; `krn/math/__init__.py` imports and lists.
2. **A native definition for each type on each hardware.** "It has to be native definitions. Stop using tables."
   NVIDIA's half functions are those of the CUDA Math API (`hcos`, `hexp`, ...). They are inline C++ of
   `cuda_fp16.hpp`, not libdevice functions: the half is converted to `f32`, the `f32` approx instruction runs, the
   result is converted back and a few listed inputs are patched. krn prints that same sequence. Metal has real half
   functions (`air.cos.f16`).
3. **No native function: build it from first principles in the type**, from operations that exist, for the halves
   and for the floats of 4, 6 and 8 bits, and compare the speed with a table. A type emulated on some hardware warns
   at compile time. No compile error for a half or a narrow operand: `exp` and `log` in every precision come first.
4. **`mulhi` runs in the precision of its operands or raises**; it widens today.
5. **One oracle for all precisions** in the tests (mpmath, with python-flint as a second), the conversion applied to
   its value; then each failing operation is studied and its error reduced.
6. **Names**: NVIDIA's first, then NumPy, SciPy's short ones, each unique (the 33 aliases leave). `rat` becomes
   `frac`, with unsigned parts for the `uq` types and an unsigned denominator. Short names for the narrow floats
   (proposed `f4`, `f6p`, `f6r`, `f8p`, `f8r`, not confirmed).
7. **Wanted**: `zip(x, sigma, gamma).map(voigt)` and `x.map(voigt, zip=[sigma, gamma])` in place of the loop.
8. **Working rules**: no commit without a fresh yes; no whole-suite or whole-gate run unless asked; questions are
   answered before work continues; one Haiku agent at xhigh effort rechecks each Apple report before it is filed.

*State of rule 1, the same night (uncommitted).* 496 files in `krn/math/core`: the 101 functions of the old
`__init__.py` and the functions of 35 family modules (Bessel, gamma, polynomials, roots, zeros and the rest), each
moved with its text unchanged by a scratch splitter that computes the imports. Checked without the suite: every
operation table is the same before and after, 14 kernel runs on the Apple GPU and the CPU are bit-identical with
the same warnings, `krn-fast` passes, and `tests/public_api.json` is regenerated. `_internals/composites.py` lists
the files whose private kernels are composite bodies, so the flush warnings read as before. *Not moved:* the 16
row modules (`complex_rows`, `half_*`, `rounded`, `integer_rows` and the like) and `classified`, whose rows are
registered from `core/_registration.py`; moving each row into its function's file is rule 2's work, by hand. The
tool that writes the "Supported on" docstring blocks still reads the old `__init__.py`.

*State of rules 2 to 4, the same night (uncommitted).* Each row below is declared in its function's own file.

- **NVIDIA, both half types, 11 functions:** `exp`, `exp2`, `exp10`, `log`, `log2`, `log10`, `sqrt`, `rsqrt`, `sin`,
  `cos`, `tanh` print NVIDIA's own definitions, read from `cuda_fp16.hpp` and `cuda_bf16.hpp` of CUDA 13
  (`_internals/nvvm/nv_half.py` for the ones that are one approximate `f32` instruction with patched operands; `sin`
  and `cos` of an `f16` are the header's reduction and polynomial as kernels, `core/_nv_trig_reduced.py` and
  `core/_nv_sin_cos.py`). On the RTX 4090 every one of the 65,536 codes of `f16` and of `bf16` gives the exact value
  rounded once, for all 11 (mpmath as the oracle), and the compiled PTX holds the vendor instructions and no table.
- **No native half function (both CPUs; `bf16` on the Apple GPU): `log`, `log2`, `log10` from first principles
  too.** The value is a power of two times a significand centred on one, the logarithm of the significand is one
  division and a series of 9 terms on integers (`core/_fixed_log2.py`), and the edge cases are read from the
  bits. Right for every code of both half types on neon, avx2 and, for `bf16`, on the Apple GPU, subnormal
  operands included.
- **No native half function (both CPUs; `bf16` on the Apple GPU): `exp`, `exp2`, `exp10` from first principles.**
  The exponent is split on the bits into a whole part and a fraction, 2 to the fraction is an integer series
  (`core/_fixed_exp2.py`, products of 32-bit counts), and the integer is placed in the type with one rounding. No
  float of any width is computed. Right for every code of both half types on neon and avx2. On the Apple GPU 9 to
  11 `bf16` codes differ, all with a subnormal result, which that GPU reads as zero.
- **Against the table** (the owner asked for the comparison), `exp` of 4.2 million values on the M4 Pro, best of 7:
  the table read 1.7 ms, the integer form 8.2 ms for `f16` and 8.9 ms for `bf16` on the CPU; 2.1 ms and 11.9 ms for
  `bf16` on the GPU. The 12 divisions of the series are most of it and can become products.

*The log of each round from 2026-11-19 to 2026-11-21 that followed these rules is in [history.md](history.md),
moved there unchanged on 2026-11-21. What `krn.math` is now is under State, and in
[01-language/math-versions.md](01-language/math-versions.md).*

## Answered by the owner, 2026-11-18 (evening)

1. **S5, one name a function: the short names.** `acos`, `atan2`, `neg`, `shl`, `pow` stay, and the NumPy long names leave. This unblocks S3 for `neg` and `shl`.
2. **Half precision: the rule was misread.** Asked whether the functions that still refuse a half should get tables filled on the host, the owner wrote: "you didn't understand what I said. I mean build everything using the native hardware or the other functions that exist from that type already". So "Half precision bodies in general, let it fail or error" does not mean refuse a half: a function of a half is built in the type itself, from the device's instructions for the type and from the functions the type already has (its arithmetic, and now its tables of `exp`, `log` and the rest), with nothing wider inside; what cannot be built that way errors. No host-filled table is wanted. Built the same evening: 95 more functions in `f16` and 127 in `bf16` are computed in the type (the state above).
3. **Stop and report** was the owner's choice for the session of 2026-11-18; the order below is still a proposal.

## Waiting on the owner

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

## Milestones

Counted from the item headings on 2026-11-18; a recount on 2026-11-21 gives the same accepted column in every row, since no item was accepted in between. Built is `[~]`, accepted `[x]`. The tier says where a milestone stands in the order above: **front** is worked now, **next** is named by a step of the order, **later** waits for the aim, **end** is last.

| # | Milestone | Tier | Open | Blocked | Built | Accepted |
|---|---|---|---|---|---|---|
| 0 | [Baseline](00-baseline/README.md) | front | 4 | 5 | 37 | 34 |
| 1 | [Language](01-language/README.md) | front | 24 | 4 | 158 | 104 |
| 2 | [Runtime](02-runtime/README.md) | front | 7 | 4 | 60 | 46 |
| 3 | [Compiler](03-compiler/README.md) | front | 22 | 4 | 78 | 26 |
| 4 | [Portable primitives](04-primitives/README.md) | front | 3 | 5 | 65 | 30 |
| 20 | [Foundation kernels](20-foundation-kernels/README.md) | front | 19 | 0 | 27 | 0 |
| 5 | [Profiling](05-profiling/README.md) | next | 153 | 0 | 23 | 2 |
| 6 | [Dense algebra](06-dense/README.md) | next | 38 | 0 | 1 | 1 |
| 8 | [Quantization and scientific math](08-numeric-formats/README.md) | next | 51 | 0 | 0 | 0 |
| 15 | [Backends and bindings](15-backends-bindings/README.md) | next | 68 | 0 | 7 | 5 |
| 7 | [Async execution](07-async/README.md) | later | 66 | 0 | 0 | 1 |
| 9 | [Text](09-text/README.md) | later | 44 | 0 | 1 | 2 |
| 10 | [Sparse algebra and vector search](10-sparse-search/README.md) | later | 66 | 0 | 0 | 1 |
| 11 | [Mixed precision and contour solvers](11-solvers/README.md) | later | 139 | 0 | 0 | 1 |
| 12 | [Neural layers and media](12-neural-media/README.md) | later | 66 | 0 | 2 | 1 |
| 13 | [Attention and decoding](13-attention-decoding/README.md) | later | 96 | 0 | 2 | 6 |
| 14 | [State space](14-state-space/README.md) | later | 53 | 0 | 0 | 0 |
| 16 | [Distributed execution](16-distributed/README.md) | later | 46 | 0 | 0 | 0 |
| 17 | [Learned tuning](17-tuning/README.md) | later | 17 | 0 | 0 | 0 |
| 18 | [Training research](18-training-research/README.md) | later | 57 | 0 | 0 | 0 |
| 19 | [Model research](19-model-research/README.md) | later | 43 | 0 | 0 | 0 |
| 21 | [Release](21-release/README.md) | end | 2 | 7 | 5 | 8 |

Why each "next" is next: M5 holds the instruments the speed work reads (the profile, the clock, the energy); M6 the products of step E; M8 the sub-byte store (`i2`, `u4`, `f4e2m1x2` are read-only today, see quantization.md and 04-primitives/memory.md) and the block-scaled product; M15 the vendor kit of the compiler lane.

## How this roadmap is used

**The pages.** This page is the state and the order. [history.md](history.md) keeps every dated section it used to hold. [route.md](route.md) is the compiler route, [upstream-bugs.md](upstream-bugs.md) the vendor findings, [references.md](references.md) the sources. Each `NN-name/` folder is a milestone: its README, and one file a feature.

The folder mirrors how the work is run:

| Level | Lives in | Who runs it |
|---|---|---|
| Roadmap | `roadmap/README.md` (this file) | the manager, the only writer of everything here |
| Milestone | `roadmap/NN-name/README.md` | the owner reviews it: runs its examples, plays with them, accepts or sends work back |
| Feature (`##`) | `roadmap/NN-name/<feature-id>.md` | one feature lead: splits it, hands tasks to implementers, reviews the whole feature |
| Task (`###`) | inside the feature file | one implementer session; deeper headings are its checklist |

- **The manager keeps the plan.** The manager (the coordinating agent session) picks ready work, cuts briefs and starts feature leads, with a roadmap tool of its own that is not part of this repository. It reads their results, updates states and checks the plan. Leads and implementers receive briefs and return results; they never edit this folder.
- **One feature, one loop.**
  1. The lead turns the brief into tasks with disjoint files.
  2. Implementers build them, each in its own worktree, running the task's check.
  3. The lead reviews the whole feature against its contracts and runs its tests and `mb run --env krn mb code rules gate --new --fix <the feature's files>`.
  4. Findings go back to implementers for at most two rounds.
  5. The lead returns `review`, `blocked` or `needs-decision` with receipts and the state changes it proposes.
  The manager orchestrates every step, since agents do not start agents.
- **A well-defined task** answers four questions in its body: **Do** (the outcome), **Needs** (code to extend, accepted dependencies, sources), **Deliver** (files, tests, examples, docs) and **Check** (the command, a success case and a failure case).
- **Features are refined just in time.** All of M0 plus `devices`, `numerics`, `errors`, `language` and `intel-gpu` are refined; their tasks have these four parts. Any other feature is refined by its lead as the first step of its round: the lead rewrites the tasks into this shape, then builds them. The manager checks and applies that rewrite.
- **Milestones are review gates, not barriers.** Any task whose dependencies are accepted may start. There are at most 20 milestones. Each has an Examples feature that makes its examples work on NVIDIA and the Apple GPU (and the CPU once its backend exists); it tests them and writes their guides. Each ends with one Milestone review (badge `review`): replay every admitted example, review tests, coverage, docs and rules. Then the owner.
- **Hardware is the manager's.** Implementers run the Apple GPU suite on the Mac. CUDA rounds go out as one batched `mb job submit` per round, to the hosts below.
- **The roadmap is newer than the code.** The code is a proof of concept. Where they disagree, the roadmap wins and the code is extended or replaced.
- **No changelog before 0.1** (owner, 2026-11-08). Where an older task's Files, Needs or Deliver line names `CHANGELOG.md`, read it as `README.md` only; this section records state instead.
- **Decide details while building.** Names, error types and messages that are not fixed here are chosen during implementation, consistent with the surrounding API (marked `Proposed:`), and checked by the lead, the milestone review and the owner.
- **Tables go to the lake, everything else to /tmp, findings to AIZK** (owner, 2026-11-08).
  - Small experiments, receipts, reviews, logs and probes go to `/tmp/krn/<task-id>/` and are never kept in the tree.
  - Data tables (benchmark and measurement results) enter the lake with `mb data lake ingest` and leave the tree at once with `mb data lake evict`. Read them back with `mb data query`.
  - Conclusions go to AIZK. Nothing ever lands in `evidence/krn/` or inside `krn/krn.py`.
- **Tool breakage never blocks a task.** An implementer who finds Mainboard, AIZK or a host broken reports it and works around it; the manager dispatches a separate fix or records it in `packages/mainboard/ISSUES.md`.
- **Only the manager talks to the owner.** Blocked decisions return to the manager, who batches the owner's questions and records the answers here as accepted Decision items.

## Compiler route

Decided with the owner on 2026-11-06 (detail: [route.md](route.md)). krn never writes or emits C or C++. It keeps its typed IR and its checks, and a `Backend` (patos `Registry`, chosen with `krn.configure(backend=...)`) takes the checked kernel from there. Built: cuda-python (NVVM IR text compiled by `cuda.core.Program`, a runtime ported from patos.cuda) and Metal (the same printer's AIR dialect, Xcode's metal-as and metallib, PyObjC Metal; 2026-11-08). The llvmlite CPU backend followed (`neon`, `avx2`; 2026-11-13). Next: the Neural Engine surface in `krn.lang.apple`. AMD (Mojo or hip-python), Intel (SPIR-V through llvmlite), Triton, TileLang, WGSL/Vulkan and MLIR are deferred; Julia is a benchmark baseline only; Tilus is unsupported on Python 3.14. The emulator was deleted on 2026-11-07; references are NumPy, Python integers and closed forms.

## Hardware

- **Mac mini, Apple M4 Pro** (local): the Apple GPU through Metal, later the CPU backend and the Neural Engine; the daily correctness machine.
- **silo, RTX 5080 sm_120a**: the main CUDA gate; also an Intel UHD 770, which waits for the deferred Intel backend.
- **pedro-cvlab RTX 4090 sm_89, crimson RTX 3090 sm_86 (GPU 1 only), gold GB10 sm_121 (aarch64), purple RTX A5000 (shared; check the card is idle)**: the CUDA architecture matrix.
- **miyabi-g, GH200 sm_90a** (PBS): batch jobs, or many short jobs through one held interactive line (`mb host hold miyabi-g`).
- Rented GPUs (vast, hpc-ai) only inside an owner-approved campaign with a cap.

## Research questions

- **M4 Portable primitives, M5 Profiling** — Which reduction orders are sensitive to rounding, and how can measured accumulation-tree analysis guide reproducibility requirements?
- **M7 Async execution** — Which staged programming model gives clear ownership and useful overlap without a general GPU coroutine scheduler?
- **M9 Text** — Can compressed Unicode tables reduce traffic without making decoding more costly?
- **M11 Mixed precision and contour solvers** — When do lower-precision updates accelerate accurate solves or decompositions after refinement cost? When are selected contour eigenpairs cheaper and reliable enough compared with alternative solvers?
- **M12 Neural layers and media** — Can reusable fused layers and streamed heads save memory and launches without changing framework semantics?
- **M17 Learned tuning** — Can cost-aware models, transferred schedules or model proposals reduce time to a verified fast kernel?
- **M18 Training research** — Can low-precision polar/SVD/QR alternatives improve Muon's cost-quality tradeoff while preserving useful optimizer geometry? How much of forward, backward and optimizer state can use FP4 at a fixed quality target, and which higher-precision islands remain necessary? When does block precision or dense-plus-sparse correction beat a uniform wider tensor in error, memory and total cost?
- **M19 Model research** — Can selected weight/gradient/Hessian information improve subspace training or quantization at a cost below the benefit? Can attention, state-space recurrence and shared depth form a useful compact language model whose valid regions fuse efficiently?

## Legend

- `[ ]` open · `[~]` active, or built with its proof to redo · `[!]` blocked · `[x]` accepted or decided · `[-]` retired (its premise is gone, such as the emulator; kept for its id and history). Numbers such as `2.3.1.4` (milestone 2, feature 3, task 1, subtask 4) come from position and change when items move; `{#id}` names never change, and `Depends:` lists ids.
- Badges: Decision asks the owner for a choice; Research needs evidence before building; Contract defines behavior; Verify checks it; Benchmark measures after correctness; Review is the milestone's closing review.
- Benchmark separates correctness, timing, profiling and bounded optimization; a completed implementation is not a performance receipt or a global optimum.
- Proposed APIs and guide examples stay planned until runnable source and target evidence exist. Vendors: Intel · AMD · NVIDIA · Apple.
