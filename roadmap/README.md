# krn.py roadmap

krn is a research-friendly typed Python kernel language: make hardware experiments quick to write, compile, inspect and revise while pursuing low-level performance. Pythonic APIs, fast first results and fast edit-to-result cycles are core goals, measured alongside correctness and runtime speed. Build reusable scientific and neural kernels that extend Torch, JAX and other engines; do not replace their model frameworks. The research questions below are hypotheses, never promised outcomes. Dependencies live in pyproject.toml and the parent Mainboard environment; its lake retains raw research and agent records, while krn.dev publishes reviewed guides and aggregates. Use owned hardware first.

The dated sections this page held until 2026-11-18 are in [history.md](history.md), unchanged. This page holds what is true now: the goals, the state, what the last week says, the order from here, and what waits on the owner.

## Goals

1. **The aim** (owner, 2026-11-16). A kernel written once runs within 1.3 times the best known implementation on the M4 Pro and on one card (#schedule-launch), through one IR in three checked stages (#ir-levels), so that a new vendor is one folder (#vendor-kit). Simplicity and a low token count are part of it: the compiler's modules shrink, and a krn kernel stays the shortest in tokens.
2. **`krn.math` as a measured surface** (owner, 2026-11-16 to 2026-11-18). Every function takes every number type it has a form for, each cell of function, type and device is measured against an exact reference, and a call with no form is a compile error that names the conversion to write (#number-tower, #math-surface).
3. **The standing priorities** (owner, 2026-11-12, in order): every example works on every owned device and is double-checked; the leaderboard and its tables; the test-runner system; the type-system migration; Python 3.15 in January 2027. The 6 foundation kernels of M20 are the workload that drives the performance work.
4. **Release last** (M21). No changelog before 0.1, and no commit, push or release without the owner's word.

## State, 2026-11-18: read this first

- **Devices.** `apple_m4` and `neon` on the Mac run every day. `sm_89` and `avx2` on pedro-cvlab (RTX 4090) run by rsync and plain ssh from an ad hoc tree, and every math gate since 2026-11-17 ran on those 4 devices. The RTX 5080, the RTX 3090, the GB10 and the A5000 have had no round since 2026-11-14. The lake drive (`/Volumes/PORTABLE`) has not answered since 2026-11-13: no `mb host` or `mb job` verb runs, records stay in `tmp/bench`, and `docs/benchmarks` cannot be regenerated.
- **`krn.math`.** The math table holds 368 functions in 27 number types (the integers, `f16`, `bf16`, `f32`, `f64`, the complex and rational types, and the 7 floats of 8 bits or fewer) on the 4 devices: 20,010 records a machine, 0 disputed, and a gate that measures only the cells a change reached (`measure --changed`). mpmath judges 262 functions over stated domains. Of the number tower, T3 and T4 are accepted, T1, T2, T5 and T6 are built, T7 (host numbers on NumPy) is open. Of the surface, S1, S2, S4, S11, S12, S13 and S14 are built in part, S3 (`overflow` as an argument), S5 (one name a function), S6, S7, S9 and S10 are open, and S8 (`f128`) is set aside by the owner.
- **Half precision, built today, in the type.** In order, a call with an `f16` or `bf16` operand takes: a row for the type (the device's instruction; the exact rows on the bits: the roundings, the directed `add`, `sub`, `mul`, `div`, the fused product, `hypot`; and `atan2` and `pow` built from the type's own functions); for a function of one value, a table of every code (62 names and 6 modes: the elementary functions, the activations, the modes of `sqrt` and `recip`, `gamma`, `gammaln`, `rgamma`, the sines of turns and of degrees, and a few closed forms, each entry mpmath's value rounded once); and else the function's own body, run in the half type with nothing wider inside (the owner's rule of the evening). A half has a measured cell for 227 functions in `f16` and 259 in `bf16` on each of the 4 devices, where it had 69 to 90, with 0 disputed cells. Refused by name: the 50 functions of `f16` and the 47 of `bf16` whose body gave a result of another kind or an error past 64 units (`_internals/half.py`), what calls them, and the bodies with a literal `f16` cannot hold.
- **Compiler lane.** C1 (the plan record) is built in its first 2 parts. L0 to L6, C2, C3, F1 to F4 and O1 to O5 are open. `compiler/capture.py` is 9,362 lines and the printer (`_internals/nvvm`) 11,726; they were 8,445 and 11,432 on 2026-11-16, so the math work grew both, against the rule that every compiler step shrinks them.
- **Speed.** Last measured on 2026-11-15: 9 of the 15 study rows within 1.3 times the best route on the RTX 4090, and 7 of 15 on the M4 Pro. Nothing since has been timed against other languages. The leaderboard in `docs/benchmarks` is of 2026-11-12 and stale.
- **Examples.** 215 scripts in `examples/working`. The last sweep of all of them was 2026-11-15 (212 of 212 on both Mac devices, 206 of 212 on the RTX 4090); the math work since then has not been swept.
- **Tests and lint.** The integration suite (285 files) passes on the Mac in one session but for one case: the first torch MPS operation after the suite's krn launches raises `AcceleratorError` once and the next one works. It fails the same way on the commit before the math work. Ruled out on 2026-11-18: memory (41 MB held, and torch's limit lifted changes nothing), the count of live command queues (2,048 do not cause it), an interrupted Metal compiler service, and either half of the suite alone. With one small MPS operation after every test module the whole suite passes (286 modules, exit 0), so the trigger is MPS left unused across a long stretch of krn launches; torch alone with MPS idle for 35 minutes does not raise. `krn-fast` and `krn-rules` pass, and the Stop hook holds a turn on either.
- **Acceptance.** In M0 to M4, 240 items are accepted and 398 are built and not accepted; the table under Milestones has each row. Acceptance is 2 or 3 passing examples and an independent reader.
- **Vendor findings** are tracked in [upstream-bugs.md](upstream-bugs.md): 2 reports wait on the owner's Apple ID (A1, A6).

## What the last week says

1. **The front moved sideways.** The aim was set on 2026-11-16 with a compiler lane of 9 steps. Since then C1 got its first 2 parts and nothing else in that lane started; the 3 days went to `krn.math`. That work was asked for and it paid: a table that gates every change, exact references, and wrong answers found and fixed on the way (the Apple GPU's `u16` overflow flag, the far tail of `voigt_profile`, `rsqrt` on the CPU, a float32 inside half and narrow functions). But no number of the aim moved, and the 2 compiler modules grew by 1,211 lines.
2. **`krn.math` has no natural end.** "Every function in every type" grows with each type and each function: 9,936 cells a device today. The work needs a stated end, or it keeps the second slot forever. The end proposed below is the table gate green, the 2 steps that rename the public surface (S3 and S5), the half functions built in the type (the owner's clarification of the same evening), and one independent review.
3. **Built is far ahead of accepted.** 398 built items in M0 to M4 carry no acceptance, 158 of them in M1, and none of the math work of 2026-11-16 to 2026-11-18 has had its independent review. One reader overstates by about half, so part of what this page calls built is not.
4. **The plan is much wider than the front.** M5 to M19 hold about 1,000 open items and 36 built ones. They are a backlog of ideas with contracts, not work in progress, and the page should say so: the table below sets each milestone in a tier.
5. **Evidence is thin where the aim is measured.** 5 days without the lake mean no fleet round, no leaderboard and one card. The aim needs timings against other languages on a quiet card, and none has been taken since 2026-11-15.
6. **The item files carry old text.** The stale-text pass counted on 2026-11-13 (317 lines naming test folders that no longer exist, about 200 naming the emulator) was never run.

## The order from here

Proposed by the manager on 2026-11-18; it keeps the approved compiler order of 2026-11-16 and reorders the second slot. It stands when the owner agrees.

**Slot 1, the compiler lane, unchanged:** C1 (finish) → L2 (operation bodies as functions) → C2 (declared reductions and scans) → F1 → O1 → L3 and C3 → the method's instruments and L4 → O2 to O4, F2 to F4, L5 → a third dialect. Each step states the line counts of the modules it touches, before and after.

**Slot 2, the side lanes, in this order:**
1. **Close `krn.math` 1.** An independent review of T1, T2, T5, S11, S12 and S14 against the table and the tests; then S3 and S5 with the short names (owner, 2026-11-18), the 2 steps that change public names, before more examples are written on the old ones; then the functions of a half that are still refused (`_internals/half.py` lists them: mostly the gamma, beta and orthogonal polynomial families), each given a body that holds in the type. After that the second slot leaves `krn.math`: S6, S9, S10 and T7 wait behind the compiler lane.
2. **Sweep and measure.** All 215 examples on the 4 devices, the kernelbench rows, and the 15 study rows against the other languages on a quiet card: the 1.3 figure of today, not of 2026-11-15.
3. **B, the runtime floor** (the launch, the sync, the allocation of a result): the cause behind most small rows that miss 1.3.
4. **Known defects:** the first MPS operation after krn launches; out-of-range reads that are silent on `apple_m4`; `T.mf32` row indexing; the tile max that races its partials; a failed output that reads as zeros (#launch-result-readiness).
5. **D (`erf`), E (the products), then F (the table, the model, the second cache level)** after C2, as approved.
6. **Roadmap upkeep:** the stale-text pass, then acceptance by examples, feature by feature, starting with M1.

**Not in the order:** M5 to M19 beyond the items the steps above name, the test-runner system (it needs the lake and the hosts), and M21.

## Answered by the owner, 2026-11-18 (evening)

1. **S5, one name a function: the short names.** `acos`, `atan2`, `neg`, `shl`, `pow` stay, and the NumPy long names leave. This unblocks S3 for `neg` and `shl`.
2. **Half precision: the rule was misread.** Asked whether the functions that still refuse a half should get tables filled on the host, the owner wrote: "you didn't understand what I said. I mean build everything using the native hardware or the other functions that exist from that type already". So "Half precision bodies in general, let it fail or error" does not mean refuse a half: a function of a half is built in the type itself, from the device's instructions for the type and from the functions the type already has (its arithmetic, and now its tables of `exp`, `log` and the rest), with nothing wider inside; what cannot be built that way errors. No host-filled table is wanted. Built the same evening: 95 more functions in `f16` and 127 in `bf16` are computed in the type (the state above).
3. **Stop and report** was the owner's choice for the session of 2026-11-18; the order below is still a proposal.

## Waiting on the owner

1. **The order above**, with the 2 answers folded in: S3 and S5 with the short names, and the half functions built in the type, as the first steps of the second slot.
2. **The lake drive**, which only the owner can reseat or replace.
3. **2 Apple reports to file** with the owner's Apple ID: A6 (the branch on the `u16` overflow flag), whose text is ready in `tmp/upstream-reports/apple-umul-overflow-i16-branch/FEEDBACK.md`, and A1 (`interleave`), whose files are kept and whose text is to be written again from the forum post.
4. **The 47 scoped lint exceptions** in `pyproject.toml` (#tooling-type-debt).
5. **Small open choices of the number tower** (#tower-decisions): `krn.fast` beyond `f32`, the parts of a `c32`, the fourth selector bit of `byte_perm`, the order of the zeros in `fmax`, and the 2 inside T7.

## Milestones

Counted from the item headings on 2026-11-18. Built is `[~]`, accepted `[x]`. The tier says where a milestone stands in the order above: **front** is worked now, **next** is named by a step of the order, **later** waits for the aim, **end** is last.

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
