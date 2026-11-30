# krn.py roadmap

krn is a research-friendly typed Python kernel language: make hardware experiments quick to write, compile, inspect
and revise while pursuing low-level performance. Pythonic APIs, fast first results and fast edit-to-result cycles are
core goals, measured alongside correctness and runtime speed. Build reusable scientific and neural kernels that
extend Torch, JAX and other engines; do not replace their model frameworks. Use owned hardware first.

This page holds what is true now: the goals, the state, one ordered list of the open work, what waits on the owner,
and the map of the milestones. Everything dated that it held before is in [history.md](history.md). The rules of the
project are the numbered list of [CONTRIBUTING.md](../CONTRIBUTING.md); this folder holds plans and state.

## Goals

1. **Direction** (owner, 2026-11-29). "The point here is going to be to write a bunch of kernels quickly and easily
   directly in python, run them on heterogeneous devices and be able to port it anywhere easily. Just like there is
   kotlin or flutter for multi app development, krn wants to be that tool." The goals do not change because a round
   is hard: a regression during development is expected, and the leaderboard is what catches it.
2. **The aim** (owner, 2026-11-16). A kernel written once runs within 1.3 times the best known implementation on
   the M4 Pro and on one card (#schedule-launch), through one IR in three checked stages (#ir-levels), so that a new
   vendor is one folder (#vendor-kit). Simplicity and a low token count are part of it: the compiler's modules
   shrink, and a krn kernel stays the shortest in tokens. Performance comes first and tokens second. On the
   leaderboard (owner, 2026-11-30): krn the fastest in 70% of the cells of every device, with cuBLAS as the reference
   of an NVIDIA matrix product ([#board-aim](05-profiling/board-campaigns.md#board-aim)).
3. **`krn.math` as a measured surface** (owner, 2026-11-16 to 2026-11-18). Every function takes every number type
   it has a form for, each cell of function, type and device is measured against an exact reference, and a call with
   no form is a compile error that names the conversion to write (#number-tower, #math-surface; the owner's rules
   are in [math-surface.md](01-language/math-surface.md#math-rules-2026-11-18)).
4. **The standing priorities** (owner, 2026-11-12, in order): every example works on every owned device and is
   double-checked; the leaderboard and its tables; the test-runner system; the type-system migration; Python 3.15 in
   January 2027. The 6 foundation kernels of M20 are the workload that drives the performance work.
5. **Release last** (M21). No changelog before 0.1, and no push or release without the owner's word.

## State, 2026-11-30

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
  - the tools to read the compiler and the card: the IL after each pass (`KRN_DEBUG_KEEP=steps`) and Nsight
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

## The order from here

One list, in order. An item names the page that holds its detail and its open sub-items. The first two follow the
owner's word of 2026-11-29 (build what krn lacks, measured first); the rest is the manager's proposal until the
owner changes it. Stopped: closing single cells with library calls where the written kernel is the question, and
any timing explained without a counter.

1. **Read the pipeline before changing it** ([pipeline-debugging.md](03-compiler/pipeline-debugging.md), steps 2
   to 5): raise on a verifier problem after each pass; remarks with names in place of free text; bisect by pass; one
   place for a lowering decision (done for staging on 2026-11-30, the placement of tiles is next).
2. **The NVIDIA product against cuBLAS** (owner, 2026-11-30: cuBLAS and nvmath are the oracle of a matrix product and
   a matrix-vector product, matching them is enough, Triton and torch only compare tokens;
   [board-campaigns.md](05-profiling/board-campaigns.md#board-product-oracle)). Built (merges `98e8f6c`, `5069c28`): the
   native fp8, fp6 and fp4 instructions, block-scaled MXFP8, the block-scaled instruction for unscaled fp8 (twice the
   rate), the transposing copy, the converting fragment store, mixed narrow pairs. Next, in measured order
   ([product-schedules.md](05-profiling/product-schedules.md#product-next), features-behind items 43 to 55):
   a. stage barriers of their own, mbarriers a slot (12% of fp8 on the RTX 5080);
   b. 32-bit index arithmetic keyed by the size class (2 to 8% of fp8);
   c. tensor-map copies feeding `mma.sync` on sm_120 (cuBLASLt's fp8 kernel: 362 us, 38 M instructions, against krn's
      674 us, 154 M);
   d. the packed NVFP4 and MXFP4 forms with a tile of packed bytes (970 TFLOPS raw);
   e. 6- and 4-bit pairs converted to e4m3 as staged, to take the doubled rate;
   f. the board's report: BEST (`packages/kbench/src/kbench/report/best.py`, 2026-11-30, in the monorepo and not
      committed) now opens with "The aim", each device's cells at the largest size class won by krn against 70%, takes
      the `nvmath` row alone as the other side where a cell has one, and counts matching it as a win; its refusal of
      "two rows of one session" no longer fires on a session that runs two languages. `L1_matmul` has an `nvmath`
      version since `56a4bba`. Left: the `nvmath` row has never run on a card, because `nvmath-python` is in the
      `krn` environment, which has no torch on Linux, and not in `bench`, which has torch (adding it re-solves
      `mb.lock`, waiting on the owner); and a board campaign with two replicates, which BEST needs to fit the spread
      between processes.
3. **Hopper, sm_90a** ([hopper.md](15-backends-bindings/hopper.md); owner, 2026-11-30: "start integrating hopper sm90
   tools into krn"): the warpgroup product (`wgmma`), tensor-map copies (shared with 2c), stage mbarriers (shared with
   2a), warp specialization with `setmaxnreg`, cluster multicast, the `stmatrix` epilogue. On a GH200 krn's float16
   product at 4096 cubed is 1,793 us against cuBLAS's 341.
4. **The leaderboard on Miyabi-G**: the 12 essential folders ran on a MIG slice (PBS 4339607; what failed is in
   [hopper.md](15-backends-bindings/hopper.md#hopper-mig-essential)) and wait for a whole node (4339592, `debug-g`),
   then the whole board in 8 `debug-g` jobs of about 8 folders. Fixes it found, for every target: a scan along an axis
   of a whole-tensor tile maps its rows across blocks (the four `L1_scan` cells refuse at `kb`), and the library's fp8
   product gets krn's native fp8 kernel as a candidate; the `bench` environment for linux-aarch64
   so the competitors run there (an `mb.lock` change, waiting on the owner); the AI agent queue requested.
5. **The scheduling features**, in the order of [features-behind.md](05-profiling/features-behind.md): the strided tile read and the
   convolution as an implicit product (8 convolution cells on the cards); several reductions of a row in one pass
   (the layer norm, the cross entropy); loops of more than one product in the ring.
   **Apple's devices as general tools** (owner, 2026-11-30): the Neural Engine, MPS and MPSGraph routes become bodies
   of `General` functions, "built flexibly into the framework so end users can use the neural engine and mps tools
   easily"; "a general graph tool and maybe a system to call tensor cores, neural engine and such generally"; the
   private APIs are allowed ("ok to call the private apis, lets just create a simple and clear interface for it"); and
   a prepared product, a plan held for one shape and its tensors and called like a kernel, which removes the host
   call that loses 512 cubed ([apple-study.md](15-backends-bindings/apple-study.md)). Built (merge `347c08a`): the
   three routes as `General` bodies and public functions under `krn.lang.apple`, the private engine calls behind
   `krn.lang.apple.npu`, `lib/graph.py` (MPSGraph, the Neural Engine, krn kernels), matrix engines named by
   `explain()`, and `lib.plan_matmul`. On the M4 Pro krn wins 10 of 27 floating product cells (float16 8 of 9, by the
   Neural Engine and a split with MPS: 13.2 TFLOP/s at 4096 cubed against MLX's 6.1), ties 14 where it calls the
   vendor's own kernel, and loses 512 cubed in every type. Left: the 13 to 19% between krn's written kernel and MLX's
   from 1024 cubed (a native-code capture of MLX's kernel), the engine as a convolution body with constant weights,
   the graph lowerings on the cards, energy, and the M5 route
   ([product-schedules.md](05-profiling/product-schedules.md#apple-matmul-table)).
6. **The forms that wait for the IL** (21 planned examples stop on them, and the leaderboard versions removed on
   2026-11-28): `tile.reshape`,
   `tile.pad` and block templates first; then exception regions, cache hints, an element packed below a byte, a
   collective under a run-time lane mask, a block-scope atomic, a constant in a tile, `print` in a kernel and a
   complex lane exchange. Each is a task of milestone 3.
7. **Delete the old printer** ([#old-printer](03-compiler/pipeline-debugging.md#old-printer)): count the builds
   that reach it over the tests and the examples, then delete what nothing reaches. The IL printer inherits from
   the old printers, which alone keeps about 146k tokens of `_internals/nvvm`, so the printer protocol of the
   backend kit comes with it. Leads of 2026-11-30: `Statements` of `_internals/nvvm` has no constructor call left
   but the CuTe subclass, and `plan_products` of `compiler/matrix.py` has no caller.
8. **The leaderboard**: re-time the board after items 1 to 6; the BEST report; the next families (products 16
   folders, reductions and pooling 12, losses 7, scans 5; [family-batches.md](20-foundation-kernels/family-batches.md));
   the same types everywhere (block-scaled formats on vectors of whole blocks); `common.toml`; the history files
   the site reads ([leaderboard-pytest.md](05-profiling/leaderboard-pytest.md)).
9. **Record and replay, step 5**: the mode system (native, repeatable, portable) deleted
   ([reproducibility.md](05-profiling/reproducibility.md)).
10. **Forms a user writes that are refused** (the probe of 2026-11-29): `out[:] = x * 2.0`, `sum(x)` of a tensor,
   `for i, value in enumerate(x)`, a `tuple[int, int]` parameter, a strided or reversed host view, a bare `Matrix`
   annotation, module constants assigned by tuple unpacking, and `lib.matmul` of two fp8 matrices at the small size.
   Then krn's own code takes the inferred forms it already has (`items(x)`, a tile kernel's launch).
11. **The owner's tasks of 2026-11-28 still open** ([owner-tasks.md](owner-tasks.md) holds each in full;
   [token-levers.md](token-levers.md) where the tokens are): comments out of `examples` and `tests/examples`;
   `async_copy` renamed `copy`; `.on` with one container keyword; `krn.lib.norms` removed; fewer tokens by
   structure; the special functions merged into families; a study of what makes a backend plug in with little code;
   one suite out of `tests/bench`, `tests/integration` and `examples`.
12. **The release** (M21): `main` pushed without publishing once the owner names the next release's deliverable.

Later, not started: **strings** (owner, 2026-11-30: "we do plan for string support later on, so we can migrate some
of cutok basic string operations to here"; `krn.data.strings` and `krn.data.columns` are the start, and Velox's
`StringView` and cuDF's string columns are the references for the layout; [text.md](09-text/text.md)); a second
NVIDIA backend that writes CUDA-Python source; types read from a checker where the compiler needs casts; **Python
3.15** (released 2026-10-09; PEP 810's explicit lazy imports would cut `import krn`'s 3.4 s), where the workspace stays
on 3.14 for now (owner, 2026-11-30). The 2026-11-30 check of every declared package against PyPI found 3.15 wheels for
torch 2.15, numpy 2.5, numba 0.68 (llvmlite), scipy, triton, cuda-bindings, cuda-core, mlx and pyarrow, abi3 wheels for
duckdb, tokenizers and tilelang, and these blockers: `nvmath-python` (NVIDIA/nvmath-python#72, "working on it") and
`cuda-cccl` (NVIDIA/cccl#11001, blockers cleared), which krn's NVIDIA extra needs; `cupy-cuda13x` (merged in
cupy/cupy#10259, next release); `numba-cuda`, in maintenance mode with no 3.15 ever (NVIDIA/numba-cuda#902), whose
successor Numba-CUDA-MLIR ships 3.15 wheels and whose removal also lifts the hold of numpy below 2.5; `h5py`
(h5py/h5py#2993), `ray` (ray-project/ray#61200), `onnxruntime` (no 3.15 wheel and no sdist), `nutpie` (filed,
pymc-devs/nutpie#380), `rustbpe` (filed, karpathy/rustbpe#9), and conda-forge's `libsass`, whose Python binding is
archived. The path: krn's own code moves from numba-cuda to Numba-CUDA-MLIR (8 files), the Mac's environments move
first, and the cards follow NVIDIA's nvmath and cccl releases; the milestones marked later below.

The earlier orders (the family batches of 2026-11-27, the IL steps of 2026-11-26, the lanes W0 to W7 of 2026-11-22)
are in [history.md](history.md); what they left open is in the items above and on the pages
[kernel-rounds.md](05-profiling/kernel-rounds.md), [winning-patterns.md](20-foundation-kernels/winning-patterns.md)
and [schedule-and-launch.md](20-foundation-kernels/schedule-and-launch.md).

## Waiting on the owner

*2026-11-30.*
1. **The next release**: its deliverable, and the version (0.0.2 in the tree, 0.0.1 released). The push waits on it.
2. **The agent's memory notes about krn** (about 45): moved into this roadmap and CONTRIBUTING and deleted, or kept.
   The note of 2026-11-30 is deleted and the rule is in "How this roadmap is kept".
3. **The special functions' place**: kept in `krn.math`, moved to a package of their own, or pruned to what the
   leaderboard and the examples call (about 85k to 120k tokens).
4. **The public names nothing calls** (such as `krn.cg.reduce`, `inclusive_scan` and `exclusive_scan`, which mirror
   CUDA's `cg::reduce`): kept or removed.
5. **`krn._internals.round` and `krn._internals.compat`** (41k tokens inside the package, unused since work is done
   by one session): removed or kept; rules of CONTRIBUTING name them.
6. **The vendor reports to file** with the owner's accounts ([upstream-bugs.md](upstream-bugs.md)).
7. **Apple's Metal 4 tensors**: an M5 for the fleet, and a one-line wrapper of `mpp::tensor_ops::matmul2d` read back for
   its AIR, as `header_link.py` does for NVIDIA ([apple-study.md](15-backends-bindings/apple-study.md#apple-study-m5)).
8. **Outside krn**: the rules engine against krn's private tree (PY-IMPO0002; `packages/mainboard/ISSUES.md`),
   crimson's root-owned cache (22 GB) and the lake drive.

## Milestones

Counted from the marked headings on 2026-11-30. Built is `[~]`, accepted `[x]`. The tier says where a milestone
stands in the order above: **front** is worked now, **next** is named by an item of the order, **later** waits for
the aim, **end** is last. Nothing was accepted since 2026-11-21: acceptance needs an independent review (rule 33),
and the work since went to the leaderboard.

| # | Milestone | Tier | Open | Blocked | Built | Accepted |
|---|---|---|---|---|---|---|
| 0 | [Baseline](00-baseline/README.md) | front | 4 | 5 | 38 | 34 |
| 1 | [Language](01-language/README.md) | front | 24 | 4 | 160 | 104 |
| 2 | [Runtime](02-runtime/README.md) | front | 7 | 4 | 61 | 46 |
| 3 | [Compiler](03-compiler/README.md) | front | 19 | 4 | 85 | 26 |
| 4 | [Portable primitives](04-primitives/README.md) | front | 3 | 5 | 66 | 30 |
| 5 | [Profiling and the leaderboard](05-profiling/README.md) | front | 155 | 0 | 27 | 2 |
| 20 | [Foundation kernels](20-foundation-kernels/README.md) | front | 30 | 0 | 29 | 0 |
| 6 | [Dense algebra](06-dense/README.md) | next | 38 | 0 | 2 | 1 |
| 8 | [Quantization and scientific math](08-numeric-formats/README.md) | next | 52 | 0 | 0 | 0 |
| 15 | [Backends and bindings](15-backends-bindings/README.md) | next | 69 | 0 | 7 | 5 |
| 7 | [Async execution](07-async/README.md) | later | 67 | 0 | 0 | 1 |
| 9 | [Text](09-text/README.md) | later | 44 | 0 | 2 | 2 |
| 10 | [Sparse algebra and vector search](10-sparse-search/README.md) | later | 67 | 0 | 0 | 1 |
| 11 | [Mixed precision and contour solvers](11-solvers/README.md) | later | 140 | 0 | 0 | 1 |
| 12 | [Neural layers and media](12-neural-media/README.md) | later | 66 | 0 | 3 | 1 |
| 13 | [Attention and decoding](13-attention-decoding/README.md) | later | 96 | 0 | 3 | 6 |
| 14 | [State space](14-state-space/README.md) | later | 54 | 0 | 0 | 0 |
| 16 | [Distributed execution](16-distributed/README.md) | later | 47 | 0 | 0 | 0 |
| 17 | [Learned tuning](17-tuning/README.md) | later | 18 | 0 | 0 | 0 |
| 18 | [Training research](18-training-research/README.md) | later | 58 | 0 | 0 | 0 |
| 19 | [Model research](19-model-research/README.md) | later | 44 | 0 | 0 | 0 |
| 21 | [Release](21-release/README.md) | end | 2 | 7 | 6 | 8 |

Why each "next" is next: M6 holds the products of the scheduling features; M8 the sub-byte store (`i2`, `u4`,
`f4e2m1x2` are read-only today) and the block-scaled product; M15 the vendor kit of the compiler lane.

## How this roadmap is kept

- **One writer.** The manager (the coordinating agent session) is the only writer of this folder (rule 38). Work is
  done by that one session; a subagent is a critic, a checker or a parallel batch, and never edits the roadmap.
- **The roadmap is the memory** (owner, 2026-11-30: "you should not be writing things in memory, delete memory and
  use the roadmap"). What the owner says about krn's plans, state or direction is written here the day it is said,
  with the date and the words. Rules go to the numbered list of CONTRIBUTING; how to run things goes to the `krn`
  skill of the workspace.
- **This page is now, the pages are the plan, history.md is the log.** The State section is updated in place with a
  new date; a section this page drops moves to [history.md](history.md), cut to its first sentences, with the commit
  that holds its full text. The order is one list; a new task enters it at its place or on the page of its item.
- **The pages.** Each `NN-name/` folder is a milestone: its README (the gate, the list of its features, its review
  item) and one file a feature. A feature is a `##` heading and a task a `###` heading, each with a mark and a
  stable `{#id}`; `Depends:` names the ids a task needs. Across milestones: [owner-tasks.md](owner-tasks.md) (the
  owner's list of 2026-11-28 in full), [route.md](route.md) (the compiler route), [token-levers.md](token-levers.md)
  (where the tokens are), [upstream-bugs.md](upstream-bugs.md) and [upstream/](upstream/) (vendor findings and
  their reproductions), [references.md](references.md).
- **A well-defined task** answers four questions: **Do** (the outcome), **Needs** (code to extend, accepted
  dependencies, sources), **Deliver** (files, examples, docs) and **Check** (the command, a success case and a
  failure case). A task is refined into this shape when it reaches the front, not before.
- **Acceptance.** `[~]` is built; `[x]` needs 2 or 3 working examples that use the item and pass (rule 50) and an
  independent review of the route they take (rule 33). The owner reviews a milestone by running its examples.
- **Measured first.** A cause enters a page only after a profiler, a counter or the kept device code showed it, and
  a number names its machine, its size and its commit.
- **Size.** The folder stays under 200k tokens (owner, 2026-11-28); finished items keep their heading, mark and
  first lines, and the longer text stays in git (`git show 25b0d25:roadmap/<page>` holds every page in full, with
  the numbered sources of each item).
- **Evidence.** Results are written under `krn/krn.py/evidence/`, enter the lake with `mb data lake ingest` and
  leave the tree with `mb data lake evict`; scratch lives in the system's temporary directory; krn has no `tmp`
  folder. The dev log goes to AIZK.
- **The roadmap is newer than the code.** Where they disagree, the roadmap wins and the code is extended or
  replaced. Names, error types and messages not fixed here are chosen while building, consistent with the
  surrounding API.

## Compiler route

Decided with the owner on 2026-11-06 (detail: [route.md](route.md)). krn never writes or emits C or C++. It keeps
its typed IR and its checks, and a `Backend` takes the checked kernel from there. Built: cuda-python (NVVM IR text
compiled by `cuda.core.Program`), Metal (the same printer's AIR dialect, Xcode's metal-as and metallib, PyObjC
Metal) and the llvmlite CPU backend (`neon`, `avx2`). Next: the Neural Engine surface in `krn.lang.apple`. AMD (Mojo
or hip-python), Intel, Triton, TileLang, WGSL or Vulkan and MLIR are deferred; Julia is a leaderboard language
only. No emulator: references are NumPy, Python integers and closed forms.

## Hardware

- **Mac mini, Apple M4 Pro** (local): the Apple GPU through Metal and the CPU backend, later the Neural Engine; the
  daily correctness machine.
- **silo, RTX 5080 sm_120a**: the main CUDA gate and the owner's desktop; also an Intel UHD 770, which waits for
  the deferred Intel backend.
- **pedro-cvlab RTX 4090 sm_89, crimson RTX 3090 sm_86 (GPU 1 only), gold GB10 sm_121 (aarch64), purple RTX A5000
  (shared; check the card is idle)**: the CUDA architecture matrix.
- **miyabi-g, GH200 sm_90a** (PBS): batch jobs, or many short jobs through one held interactive line.
- Rented GPUs only inside an owner-approved campaign with a cap.

## Research questions

Hypotheses, never promised outcomes.

- **M4, M5.** Which reduction orders are sensitive to rounding, and how can measured accumulation-tree analysis
  guide reproducibility requirements?
- **M7.** Which staged programming model gives clear ownership and useful overlap without a general GPU coroutine
  scheduler?
- **M9.** Can compressed Unicode tables reduce traffic without making decoding more costly?
- **M11.** When do lower-precision updates accelerate accurate solves or decompositions after refinement cost? When
  are selected contour eigenpairs cheaper and reliable enough compared with alternative solvers?
- **M12.** Can reusable fused layers and streamed heads save memory and launches without changing framework
  semantics?
- **M17.** Can cost-aware models, transferred schedules or model proposals reduce time to a verified fast kernel?
- **M18.** Can low-precision polar, SVD or QR alternatives improve Muon's cost-quality tradeoff while preserving
  useful optimizer geometry? How much of forward, backward and optimizer state can use FP4 at a fixed quality
  target, and which higher-precision islands remain necessary?
- **M19.** Can selected weight, gradient or Hessian information improve subspace training or quantization at a cost
  below the benefit? Can attention, state-space recurrence and shared depth form a useful compact language model
  whose valid regions fuse efficiently?

## Legend

- `[ ]` open · `[~]` active, or built with its proof to redo · `[!]` blocked · `[x]` accepted or decided · `[-]`
  retired (its premise is gone, such as the emulator; kept for its id and history). `{#id}` names an item and never
  changes when items move.
- Badges: Decision asks the owner for a choice; Research needs evidence before building; Contract defines behavior;
  Verify checks it; Benchmark measures after correctness; Review is the milestone's closing review.
- Benchmark separates correctness, timing, profiling and bounded optimization; a completed implementation is not a
  performance receipt or a global optimum.
- Proposed APIs and guide examples stay planned until runnable source and target evidence exist.
