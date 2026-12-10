# The owner's tasks of 2026-11-28 {#owner-tasks}

The list the owner gave on 2026-11-28, with its state as the front page held it until 2026-11-30, unchanged.
The front page's order names the open items; this page keeps each item's detail and its open parts, so nothing
to do is lost. A state changed since is noted under the list.

For the current implementation priorities and their verification criteria, see the [December 4 roadmap](README.md#the-order-from-here).

**The owner's tasks of 2026-11-28, in order** ("reorganize the code and ensure that everything is kept simple and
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
   plus 4 of its own, now planned too: 645 `acopy`, 910 `breakpoint()`, and the notebooks 115 and 900 with a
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
   lane mask (5), a block-scope atomic (4), a constant in a tile (4), `print` in a kernel (3), `acopy` (2), a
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
   (120 uses in 40 files). Done 2026-12-02 (owner: "start async functions with a like acopy"): `nv.async_copy` is
   `nv.acopy` and the cooperative groups' `memcpy_async` is `amemcpy` (CONTRIBUTING rule 55).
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
   text and comments); optimizing strided tile reads (all eight strided convolution cases now use the public
   `Conv` family); scipy in the julia environment; consolidating the environments installed from `tests/bench/harness`
   and `packages/kbench` so resume and reporting can load in the same pytest process
   ([reproduction](../docs/leaderboard-bugs.md#collecting-the-two-benchmark-harnesses-together)); the folders
   under topics; the 6 narrow types; first-call and warm-up times kept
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

## December 2 priorities

All 16 whole-Hopper Board 8 jobs returned shell status zero. The krn receipts cover 63 of 64 folders and the competitor receipts cover 39. The original pipelines masked pytest failures. The Mac folder-by-folder pass recorded 555 correct krn cells. Julia and Mojo coverage remains open. Separately, all 37 RNG integration checks passed on the M4 Pro CPU/Metal GPU and the Grace CPU/Hopper MIG slice. [Evidence and bug log](../docs/leaderboard-bugs.md)

1. Replicate the leaderboard on the M4 Pro, Grace and whole Hopper. Carry forward each reproducible failure in the [campaign log](../docs/leaderboard-bugs.md). Resume other mb hosts as capacity opens. Additional backend implementations are deferred.
2. Grace and Hopper verified 4,097 lookups from a fully initialized 23.5 GiB host table on a 23 GiB MIG slice. Compare the staged version with direct coherent reads and a hot-row cache. Measure repeated latency, throughput and peak HBM allocation. [GH200 plan and evidence](02-runtime/superchip.md#superchip-larger)
3. The typed Philox key supports labelled and split streams. Uniform, Bernoulli and standard Normal have indexed host and kernel draws. Next add exact bounded integers, broadcastable parameters, and shared-tile and strided destination draws. Measure sequential and counter-based generators through the leaderboard. [Distribution and tensor plan](04-primitives/random-distributions.md)
4. Consolidate the 39 memory notes by topic while reducing the roadmap to its size budget. Move the ten remaining module docstrings during the corresponding file cleanups. Keep the existing Neural Engine API findings with that module's design work. The Airy tests now pass on the M4 Pro and on Grace and Hopper within the original timeout. The Mac two-case runtime went from 168 to 130 seconds. [Compiler measurements](../evidence/bench/gh-products-1202/compiler/) · [Miyabi replay](../evidence/bench/gh-products-1202/mig-compiler-rng/airy.log)
5. Pair krn and vendor matrix products, including cuBLAS, across sizes and types. Revisit occupied hosts. The standalone M4 Neural Engine product passed with nine synchronized samples. Add the engine placement to kbench and time it in independent processes. Philox has a four-device, four-replicate comparison on the native multiply-high implementation. [Neural Engine probe](../evidence/bench/board8-repair/npu/) · [Philox measurements](../evidence/bench/philox-native-1202/report/philox.md)
6. Mainboard handles the GPU count that Miyabi’s MIG queue supplies and isolates editable dependency solves from installed environments. MIG jobs now inherit the selected queue’s memory and walltime limits. A paused Pueue group is visible in job logs. Migrate existing finding identities before changing line-one anchors.
7. Simplify leaderboard campaigns by defining cells and replicate order once, recording the mb job and source snapshot with each result, and sending completed runs to BEST. The supported entry point today is `mb run pytest` on one benchmark folder. [Campaign workflow](../docs/leaderboard-bugs.md#environment-and-next-runs)
8. Check the Apple and CUDA whole-generator interfaces against krn's counter, word order and offset rules. The native multiply-high primitives already serve Philox on both GPU vendors. The Apple graph probe returned a different stream, and the optional cuRANDDx header was absent on Miyabi. [Vendor interface findings](04-primitives/random-distributions.md#apple-and-cuda-interfaces)

Board 8 recovery accounts for 63 of the 64 whole-Hopper krn folders. Job 4360019 passed the original-size pointwise convolution on the full GPU. Job 4360139 recovered the 64th folder, normalization. It recorded 39 correct rows, five timing-only and six timeouts. Job 4361778 replays the 11 unresolved cases on whole Hopper. The original product coverage contains both krn and cuBLAS measurements in two of 28 cells. Jobs 4360450 and 4360454 request four independent processes per implementation on whole Hopper. Confirm the receipts and measure the other reference cells before calculating the target win share. BEST and the scaling grid now recover the longest compatible snapshot per session. [Receipt audit and individual repairs](../docs/leaderboard-bugs.md#board-8-receipt-audit-and-replays)

## Changed since, 2026-11-30

- Item 4: the planned examples are 21 (205 work). Every leaderboard kernel takes the IL path at the small size on the
  RTX 5080; the count over the tests and the examples is still to make, then the deletion
  ([#old-printer](03-compiler/pipeline-debugging.md#old-printer)). `acopy` is no longer a waiting form for a
  staged product: `pipelined(..., stages=n)` builds the asynchronous ring itself (`2828988`).
- Item 12: done on 2026-11-30. The front page is the goals, the state and one ordered list; this list lives here.
- Item 18: steps 1 to 4 of record and replay are built (`e8ee1fc` to `29f7e30`); step 5, deleting the mode system,
  is open.
- Item 19: normalization over any run of axes is built (`e8ee1fc` to `29f7e30`); removing `krn.lib.norms` is open.

### Leaderboard, attention and debugging

1. Fill the distinct case, format and size cells on M4 CPU/Metal, Grace, whole Hopper and each MIG profile. The report shows each execution target within its system. The separate historical totals count retries. [Current coverage](../evidence/bench/leaderboard/README.md) · [Confirmed bugs and hardware replays](../docs/leaderboard-bugs.md#gh200-and-m4-verification-on-december-2)
2. Dense forward prefill and single-query KV-cache decoding have working KRN implementations and independent references. Finish the larger-size sweeps, compare SDPA, FlexAttention, Triton and upstream FlashAttention versions on supported hardware, then qualify jagged inputs. [Attention cases and comparison conditions](13-attention-decoding/attention.md)
   Whole Hopper and MIG both passed every eligible decoding rung through one million keys. Prefill timing above 10,000 tokens remains open. Original FA2 and FA3 passed FP16 prefill and decoding at 1,024 keys on MIG. Both native BF16 implementations exceeded the shared tolerance there. On M4, keeping one cooperative projection per active length reduced input staging in both processes with changing requests. [Hopper coverage](05-profiling/board-campaigns.md#leaderboard-cases) · [Attention measurements](13-attention-decoding/attention.md)
3. Carry the TLX study into a Hopper pipeline experiment. Verify participating warp groups and stage ownership in the compiler, then measure overlap of transfers, QK, softmax and PV on hardware. [Device pipeline study](07-async/device-pipelines.md)
4. The source breakpoint works in CUDA-GDB on whole Hopper. The joint host/device LLDB session needs an accelerator plugin and a demonstrated stop/resume on each target. [Debugger evidence and adoption plan](05-profiling/debugging.md)
