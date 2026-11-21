# krn.py roadmap

krn is a research-friendly typed Python kernel language: make hardware experiments quick to write, compile, inspect and revise while pursuing low-level performance. Pythonic APIs, fast first results and fast edit-to-result cycles are core goals, measured alongside correctness and runtime speed. Build reusable scientific and neural kernels that extend Torch, JAX and other engines; do not replace their model frameworks. The research questions below are hypotheses, never promised outcomes. Dependencies live in pyproject.toml and the parent Mainboard environment; its lake retains raw research and agent records, while krn.dev publishes reviewed guides and aggregates. Use owned hardware first.

The dated sections this page held until 2026-11-18, and the log of `krn.math` it held until 2026-11-21, are in [history.md](history.md), unchanged. This page holds what is true now: the goals, the state, what the last week says, the order from here, and what waits on the owner.

## Goals

1. **The aim** (owner, 2026-11-16). A kernel written once runs within 1.3 times the best known implementation on the M4 Pro and on one card (#schedule-launch), through one IR in three checked stages (#ir-levels), so that a new vendor is one folder (#vendor-kit). Simplicity and a low token count are part of it: the compiler's modules shrink, and a krn kernel stays the shortest in tokens.
2. **`krn.math` as a measured surface** (owner, 2026-11-16 to 2026-11-18). Every function takes every number type it has a form for, each cell of function, type and device is measured against an exact reference, and a call with no form is a compile error that names the conversion to write (#number-tower, #math-surface).
3. **The standing priorities** (owner, 2026-11-12, in order): every example works on every owned device and is double-checked; the leaderboard and its tables; the test-runner system; the type-system migration; Python 3.15 in January 2027. The 6 foundation kernels of M20 are the workload that drives the performance work.
4. **Release last** (M21). No changelog before 0.1, and no commit, push or release without the owner's word.

## State, 2026-11-21: read this first

- **Devices.** 6 devices were measured on 2026-11-20 and 2026-11-21: `apple_m4` and `neon` on the Mac, `sm_120a` on silo (RTX 5080), `sm_89` and `avx2` on pedro-cvlab (RTX 4090, i9-13900K), `sm_86` on crimson (RTX 3090, GPU 1). The CPUs of silo and crimson cannot be timed: a launch there takes 2 to 6 ms and moves. The GB10 was not run (another user held its GPU) and the A5000 was not tried. Every host runs by rsync and plain ssh from an ad hoc tree: the lake drive (`/Volumes/PORTABLE`) has not answered since 2026-11-13, so no `mb host` or `mb job` verb runs and records stay in `tmp/bench`.
- **`krn.math`.** 375 names. A function has up to 3 versions for a number type on a device, picked by `method=` (`"native"`, `"precise"`, `"approx"`); a version a type lacks raises `MethodNotImplemented` when the kernel is compiled; a call that names none takes the fastest. 17 functions take the keyword: exp, log, sin, tanh, and cos, tan, asin, acos, atan, sinh, cosh, exp2, expm1, log2, log10, log1p, rsqrt. The rule for a body is the device's own function unless a body of krn's measures faster: 8 bodies or rows written for a GPU or a CPU lost and were removed, and every CPU body of exp, log and sin stayed (1.5 to 5 times faster than libm). The table tool measures the largest error and the speed of each cell (what a function adds to a launch that copies a million elements) on 46 number types, the 19 below a byte for 5 functions only; `f128` is in no table. The site's table holds 30 functions (`krn.dev/data/math/functions.json`, page `results/math.mdx`; the site's build fails before it renders the page, on the compatibility matrix). The ledger gate (`measure --changed`, `bounds.json`) has not run since the versions, so its keys are stale. The plan, the patterns and the list of 30 are in [01-language/math-versions.md](01-language/math-versions.md).
- **Half precision.** As on 2026-11-18 ([history.md](history.md)), and on NVIDIA the approximate version of a half is now the approximate `f32` function rounded once, for exp and tanh (a tanh of an `f16` 6 times cheaper at the same error).
- **Compiler lane.** Where it was on 2026-11-18: C1 built in its first 2 parts, nothing else started. `compiler/capture.py` is 9,979 lines and the printer (`_internals/nvvm`) 11,990; they were 9,362 and 11,726 on 2026-11-18, so the math work grew both again.
- **Speed.** Every cell of the math table is timed since 2026-11-20. Nothing has been timed against other languages since 2026-11-15, and the leaderboard in `docs/benchmarks` is of 2026-11-12.
- **Examples.** 215 scripts in `examples/working` and 171 folders in `examples/kernelbench`. No sweep since 2026-11-15. The defaults of exp and log on a GPU are approximate since 2026-11-20: the examples test is running on the RTX 3090, with 8 failures in its first third that have no names yet.
- **Tests and lint.** 299 integration files. The suite has not run in full since 2026-11-18. On 2026-11-21 the 18 files that call exp, log or sin ran on the Mac (253 of 257) and on the RTX 4090's host (252 of 257); the 5 failures were tests of the device's own exp and of a 3-unit bound on log, fixed by naming the version, and the 5 files pass on the Mac since. The rules gate reports docstring openings past their length in `exp.py`, `log.py` and `sin.py`.
- **Uncommitted.** 172 files differ from `a3c65fa` (2026-11-18), the one-function-a-file layout of `krn/math/core` among them. No commit without the owner's word.
- **Acceptance.** Where it was: in M0 to M4, 240 items accepted and about 400 built and not accepted. In M0, M1 and M2 together 184 of 491 live items are accepted (34, 104 and 46), 259 are built and not accepted, 35 are open. Nothing of the math work of 2026-11-16 to 2026-11-21 has had its independent review, so none of it is accepted.
- **Vendor findings** are tracked in [upstream-bugs.md](upstream-bugs.md): 2 reports wait on the owner's Apple ID (A1, A6).

## What the last days say

1. **The front is still sideways.** The compiler lane has not moved since 2026-11-16. 5 days went to `krn.math`, by the owner's direction.
2. **`krn.math` has an end now.** The owner, 2026-11-21: about 30 basic functions working, then the functions that are not one value to one value, and the problems of kernelbench. 17 of the 30 take `method=`, and 7 need no keyword.
3. **The measurement changed what is believed.** Bodies written on the timings of 2026-11-19 were 3 to 5 times slower than the vendor's function once a cell was timed beside a copy, with no cache flush and with the device held at its working clock. A speed claim written before 2026-11-20 holds only if the table repeats it.
4. **Built is further ahead of accepted.** No review of any math work, and 172 files uncommitted for 3 days: the largest risk on the page.
5. **Evidence is thin where the aim is measured.** No timing against another language since 2026-11-15, and the lake has been away for 8 days.
6. **The item files carry old text.** The stale-text pass counted on 2026-11-13 was never run.

## The order from here

Proposed by the manager on 2026-11-18 and revised on 2026-11-21 for what the owner decided since. Slot 1 is unchanged.

**Slot 1, the compiler lane, unchanged:** C1 (finish) → L2 (operation bodies as functions) → C2 (declared reductions and scans) → F1 → O1 → L3 and C3 → the method's instruments and L4 → O2 to O4, F2 to F4, L5 → a third dialect. Each step states the line counts of the modules it touches, before and after.

**Slot 2, the side lanes, in this order:**
1. **Close the 30 basic functions** (owner, 2026-11-21), by the order of [01-language/math-versions.md](01-language/math-versions.md): the approximate bodies the table justifies (sqrt and rsqrt on NVIDIA, the sine on the Apple GPU), a kernel for cos on a CPU, where it costs 4 times sin, `method=` on sqrt and pow when each has a second version, the integer domains the table lacks, and a bound for each version from an exhaustive run. Then an independent review of the versions and of the rule, the ledger gate measured again, and a commit when the owner says.
2. **Sweep and measure.** All 215 examples on the devices, since the defaults of exp and log changed: the RTX 3090 run to its end, then the Mac and the RTX 5080; the kernelbench rows; the 15 study rows against the other languages on a quiet card.
3. **Functions that are not one value to one value** (owner, 2026-11-21): a reduction, a prefix, a normalization over an axis, a function of a whole vector. First an inventory of `examples/kernelbench` and of the reductions of `krn.lib`, read with the table's reader. It meets C2 of slot 1.
4. **B, the runtime floor.** Now measured: a launch costs 0.19 ms on the Apple GPU, 0.37 ms on the M4 Pro's CPU and 0.8 ms on the i9-13900K, whatever it runs.
5. **Known defects:** the first MPS operation after krn launches; out-of-range reads that are silent on `apple_m4`; `T.mf32` row indexing; the tile max that races its partials; a failed output that reads as zeros (#launch-result-readiness); and 2 found on 2026-11-20, a second CUPTI client that silences krn's profiler, and a parse cache of 128 modules that a closure of `krn.math` outgrows (`packages/mainboard/ISSUES.md`).
6. **D (`erf`), E (the products), then F (the table, the model, the second cache level)** after C2, as approved.
7. **Roadmap upkeep:** the stale-text pass, then acceptance by examples, feature by feature, starting with M1; and the debugger, not exercised yet (`breakpoint()` in a kernel, an attach to a running process).

**Not in the order:** M5 to M19 beyond the items the steps above name, the test-runner system (it needs the lake and the hosts), and M21.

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

*2026-11-21:* a commit of the math work (172 files since 2026-11-18); an independent review of the versions and
of the native rule; the suite in full, once, now that a default changed.

1. **The order above**, with the 2 answers folded in: S3 and S5 with the short names, and the half functions built in the type, as the first steps of the second slot.
2. **The lake drive**, which only the owner can reseat or replace.
3. **2 Apple reports to file** with the owner's Apple ID: A6 (the branch on the `u16` overflow flag), whose text is ready in `tmp/upstream-reports/apple-umul-overflow-i16-branch/FEEDBACK.md`, and A1 (`interleave`), whose files are kept and whose text is to be written again from the forum post.
4. **The 47 scoped lint exceptions** in `pyproject.toml` (#tooling-type-debt).
5. **Small open choices of the number tower** (#tower-decisions): `krn.fast` beyond `f32`, the parts of a `c32`, the fourth selector bit of `byte_perm`, the order of the zeros in `fmax`, and the 2 inside T7.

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
