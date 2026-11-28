## [~] IR levels: one IR in three legal stages {#ir-levels}
Depends: #semantic-ir #routes-plan #schedule-stage
Refs: 61, 393, 551, 552, 553, 554, 555, 556, 557, 558, 559, 560, route.md, routes-simplification.md, ../20-foundation-kernels/schedule-and-launch.md

**Owner question, 2026-11-16.** Should krn have its own lower representation, as CUDA Python has, so that the language lowers to an IR, then to a vendor IR, then to an architecture IR, and only then to NVVM IR or AIR? How do papers and libraries do it, and how would krn support several vendors, including ones we do not know yet? Studied the same day: two readers collected primary sources on 14 Python kernel compilers and 12 compiler infrastructures (session studies `dsl-compilers.md` and `ir-infrastructure.md`, every fact with the file or page it was read from, unread points marked), and four measurements were run on the M4 Pro. Nothing in the compiler was changed.

**Answer.** Yes to one more explicit level, and to making the levels checkable. No to a vendor IR and an architecture IR as two further languages. None of the twelve systems in the table below shows them (Taichi's and tinygrad's last steps were read only in part). A vendor and an architecture are stated as which operations are legal, which rewrite rules apply and which capability facts hold, over one IR. So krn keeps one IR with one vocabulary, one verifier and one text format, and gives it three stages, each defined by the nodes that may appear in it. The vendor is the third stage. The architecture is a ranked row inside it, as an operation row is today.

### What krn has today, measured {#ir-levels-today}
- **Levels.** Python source read as `ast` (capture, `compiler/capture.py`, 8,445 lines). The typed IR of `compiler/ir.py` (74 classes, grammar version 25, a tree of expressions and statements). Two passes (`CheckWellFormed`, `CheckCollectives`). The LLVM text printer of `_internals/nvvm` (11,432 lines) with a `Dialect` class a target (`nvvm`, `air`, `host`). Then the vendor compiler (libNVVM to PTX to a cubin, `metal-as` to a metallib, the llvmlite JIT).
- **The two levels hold four jobs.** Capture reads the source, resolves types, expands every operation body, chooses loops and geometry, and reads target facts, since a `Target` exists before capture and its attributes fold into the kernel. So the IR that comes out is already for one target and one schedule. The printer then lowers and spells in one step: `tiles.py` alone is 2,089 lines that decide staging, fragments and reduction trees while writing text.
- **What that costs, measured 2026-11-16 on the M4 Pro (scripts and logs in the session study, `stages.py`, `first_launch.py`, `chain_profile.py`).** A first launch on `apple_m4` takes 279 ms for a kernel with one `math.sin`, 683 ms with three and 1,506 ms with six on a quiet machine (285, 816 and 1,659 ms in a first run beside a type checker), so 200 to 270 ms a call. The same kernels take 13 to 19 ms on `neon`, where `sin` is the native library call. On Apple `sin` has a composed part (its native row holds up to |x| = 8192, with an integer range reduction above), and each call expands that body again into the caller's tree. In the nine-call kernel the profile (`chain_profile.log`) shows 108 expansions, 785,341 calls of `validity.children`, 1,187,082 of `space.nested` and 494,561 of `dataclasses.fields`: the tree is walked again by every analysis, and a shared value is a repeated subtree. For a kernel with no composed call, krn's own share is small: under the profiler, capture 0.8 to 1.4 ms and the printer 1 to 3 ms.

### What other compilers do {#ir-levels-survey}
Read from each project's sources on 2026-11-16. "Own levels" counts the representations the project defines between the Python function and the borrowed back end.

| System | Own levels | Where vendors split | How an architecture is stated |
|---|---|---|---|
| numba-cuda | Numba IR, typed Numba IR, then LLVM IR by llvmlite | NVIDIA only, at `CUDABackend` | a compute capability argument; libNVVM selects instructions |
| cuTile | HIR, IR, then CUDA Tile bytecode | NVIDIA only, at `tileiras` | `sm_arch`, a bytecode version, `check_dtype_support` |
| CuTe DSL | PyIR (SSA), then MLIR with a `cute` dialect | NVIDIA only | one Python package an instruction family (`warp`, `warpgroup`, `tcgen05`) |
| Triton | TTIR, TTGIR (layouts, pipelining), then LLVM IR | `third_party/<vendor>/backend` (nvidia, amd) | capability checks and pass options in one pipeline |
| Tilus | Tilus IR, then a vendored Hidet IR | at its CUDA instruction emitters (AMD not verified) | one emitter module an instruction family (`wgmma`, `tcgen05`) |
| Taichi | one IR in its C++ core | `codegen/` folders (llvm, spirv, dx12) | not read |
| tinygrad | one UOp graph, rewritten by pattern passes | the `Renderer` handed to the rewrite | tensor-core patterns in the rewrite |
| GPUCompiler.jl | Julia IR, then one LLVM IR | named hooks of a target object (`finish_module!` to `mcgen`) | fields of the target value |
| MLIR `gpu` path | dialects in one infrastructure: `gpu`, then `nvvm`, `rocdl` or `spirv` | a target attribute on `gpu.module` | `chip` and features on that attribute |
| AdaptiveCpp | one generic LLVM IR, lowered at run time | one `llvm-to-backend` a back end | IR constants set at the second stage |
| Slang | one IR, target-neutral legalization, then a legalization a target | the per-target legalize and emit files | capability atoms, required as a disjunction of conjunctions |
| TVM | Relax, then TensorIR | target translation | intrinsics expanded by lowering passes |

Four things follow.
1. **No vendor IR and no architecture IR as separate languages.** MLIR, the design the question is closest to, says so of itself: a dialect groups operations under a namespace and "Ops from different dialects can coexist at any level of the IR at any time". The `nvvm` and `rocdl` dialects are vendor operations inside the shared IR, chosen by a target attribute.
2. **An architecture is never a level.** Triton tests `capability >= 90`, cuTile passes `sm_arch`, CuTe and Tilus keep a module an instruction family, Slang declares atoms. krn's `Feature`, `Minimum` and the row rank of `operation.resolve` are the same idea, already built.
3. **A level is added only where a rewrite needs what the next level has lost.** Triton's second level adds layouts, pipelining and warp specialization. What separates cuTile's two was not read. The MLIR paper gives the rule ("Attempts to raise semantics once lowered are fragile") and names the price: "a risk of internal fragmentation due to poorly compatible abstractions", and "very little guidance on what should be done".
4. **The last step is kept thin.** TVM states it: "the final code generation phase is as lightweight as possible. Vast majority of transformations and lowering should be performed before". krn's printer is the opposite today.

### The design: three stages of one IR {#ir-levels-design .contract}
A stage is a set of legal nodes with a verifier. A lowering takes a kernel from one stage to the next and names the nodes it removes. The text format prints the stage in its header, and `explain()` can show a kernel at each.
1. **Portable.** What the source says: maps, declared reductions and scans, products, tiles, struct values, calls of operations. No target, no schedule, no lanes. One capture serves every device, so this is what the second cache level stores (#cache-default), and a new target needs no recapture. AdaptiveCpp's first stage is the model.
2. **Planned.** The plan applied (#schedule-stage, step C1): the dispatches, the level of each loop, lanes and groups, memory spaces, barriers, staging, asynchronous copies. It is a machine model common to every GPU and to the CPU (a grid of blocks, groups of lanes, memory a block shares, barriers, atomics), read as numbers from the target (the group width, the shared bytes) with no vendor instruction in it. MLIR's `gpu` dialect and Triton's TTGIR are the models.
3. **Legal.** Every node has a spelling in the target's dialect. Vendor nodes live here under the vendor's name (`nv.mma_sync`, `nv.cp_async`, `apple.simdgroup_matrix`), and they are the same names `krn.lang.<vendor>` exposes. A rewrite from stage 2 to stage 3 is a row keyed by target class, features and minimum, ranked by the rule of `operation.resolve`, with a tie refused at registration. The difference between sm_80, sm_90 and sm_100, or between Apple families, is a row. The printer then only spells.

Four rules hold the design together.
- **Values, not trees.** Below capture a kernel is a list of values in single-assignment form inside structured regions (loops and branches stay regions, as in MLIR's `scf` and in Triton, because a barrier's meaning depends on which threads reach it: the `convergent` defect of #apple-partial-round-stale). A value is built once and an analysis is stored on it once.
- **An operation body is a function.** It is captured once for its operand types and target row, verified once, and called. The printer emits it as an internal function and LLVM inlines it. This is what the 200 to 270 ms a call asks for.
- **One target object with named hooks.** `Dialect` grows from spellings into the interface GPUCompiler.jl has: the legal node set, the legalization rows, a finish step for the module, a validity check and the build. A vendor we do not know yet is then four things and nothing else: a `Target` subclass of facts, a `Dialect`, its rows, and its `krn.lang.<vendor>` nodes. The test of the design is that capture and the planner are not edited.
- **Capabilities as sets with implications.** A row requires a disjunction of conjunctions of `Feature` members, and a feature may imply another, as Slang's atoms do. A missing one is refused by name with the target and the way out, as today.

### What not to adopt {#ir-levels-not}
- **MLIR itself.** The AIZK note of 2026-11-08 already weighed it: a C++ API, LLVM 23 beside llvmlite's 22, and a second IR. Nothing read today changes that. Its design is what we take.
- **xDSL as a dependency.** It is the Python-native MLIR (Apache-2.0 with the LLVM exception, Python 3.11 to 3.15, a `gpu` dialect and no vendor dialect). Measured here, xDSL 0.76.0 on Python 3.14 on the M4 Pro (`/tmp/krn/xdsl-probe/probe.py`): import 337 ms the first time and 112 ms after, and for each operation 8 us to build, 7 us to verify, 9 us to rewrite and 5.6 us to print. A kernel of 1,000 operations costs about 30 ms to build, verify, rewrite once and print, against 2 to 4 ms for krn's own capture and printing of a small kernel and a cold libNVVM compile of 6 to 12 ms (route.md, trial B1). krn keeps its slotted `@node` values and copies the ideas: an operation declared once with typed operands, one generic verifier, rewrite patterns, and MLIR's textual shape.
- **A second compiler level per vendor.** Rejected above. Direct PTX stays the diagnostic tool of #schedule-routes.

### Plan {#ir-levels-plan}
Each step is behavior preserving and holds the gate the route work already uses: the instruction-level IR of the examples and every result unchanged, on both Mac devices and on a card. The steps join the approved order of #schedule-plan, they do not replace it. All of them edit lane C.

#### [~] L0. Stages that can be checked {#ir-stage-verifiers}
Built in the IL copy on 2026-11-26: `verify.portable`, `verify.planned`, `verify.legal` and `verify.dispatches`, with
divergence and shared-memory checks (#ir-levels-state).
**Measured first, 2026-11-16 (`census.py`: every working example run with the kinds at `boundary.lower` recorded; 602 lowered kernels of 194 examples, 403 on `apple_m4` and 195 on `neon`).** (1) The names of the `Intrinsic` nodes that reach a printer are already general: 71 on `apple_m4` (`grid.thread_rank` in 608 uses, `block.index.x`, `warp.shfl_xor`, `libm.exp`, `fast.exp`, `general.saturating_add.i8x4`), and the dialect spells each. So no vendor name is in the IR today, and the legal stage's vendor nodes begin with step L4. (2) Twenty kinds carry a block of lanes as one value (`TileLoad`, `TileStore`, `TileAssign`, `SliceExpr`, `Fill`, `Reduce`, `Accumulate`, `Blocked`, `Local`, `Arange`, `Transpose`, `Pad`, `Reshape`, `Unfold`, `Repeat`, `Conv`, `Relayout`, `FromFragment`, `FragmentRead`, `RingRead`) and are lowered inside the printer: about 120 of the 403 `apple_m4` kernels hold one. They are the whole worklist of L4. (3) The schedule is in capture: `items` loops arrive as arithmetic on `grid.thread_rank`, which is what C1 lifts into the plan. So the two boundaries are known, and this step is only their names: it is built with L1 (the portable boundary) and L4 (the legal one), not as a step of its own.

**Do.** A `Stage` on `Kernel` and one verifier a stage that lists its legal nodes. The three boundaries that are implicit today (after capture, before the printer, inside the printer) become three checks. **Check.** Every example verifies at each boundary, and a kernel with a vendor node at the portable stage is refused by the verifier, naming the node. With C1.

#### [ ] L1. The plan record {#ir-planned-stage}
This is step C1 of #schedule-plan, unchanged. It defines the boundary between the portable and the planned stage.

#### [~] L2. Operation bodies as functions {#ir-operation-functions}
Partial on 2026-11-26: `Call`, `Function` and `Kernel.functions` are in the IR, the bridge maps them, and the inline
pass expands them for today's path; capture does not emit them yet (held, design in builder-2's handover).
**Do.** A composed body is captured once for its operand types and row into an IR function, and a call site holds a call. The printer emits an internal function with the inline attribute the row asks for. The record of which body a kernel reached (the digest `operation` keeps) is unchanged. **Check.** The six-call `sin` kernel's first launch on `apple_m4` under 350 ms (1,506 today) and within 1.3 times the one-call kernel; results bitwise equal on the examples; the steady time of the fifteen study folders unchanged. Recommended right after C1 and before C2: the math library is growing by composed routes, and every one of them pays this.

**The path today, read from the code on 2026-11-16 (one reader, file and line for each).** `call_operation` to `expand_operation` to `lower_operation` to `inline` to `expand` (`capture.py` 3548 to 4063). A body's statements are appended to the caller's open statement list and its result is an expression. A scalar argument is assigned to a fresh variable once; an argument annotated `F | float` that the body does not reassign is substituted, so it is evaluated at every read. A `for` over a `range` stays one IR `For`. Nothing of an expansion is cached below the launcher's plan: `resolve` is cached by its key, a body's parse by its text, and each capture expands every call site again. Analyses then walk the result node by node (`validity.children` reflects the dataclass fields at every node, `space.nested` has no memo, `ir.inlined` rebuilds a subtree for each `Local`).

**What one call is, measured 2026-11-16 (`sin_kinds.py`).** On `apple_m4` a kernel with one `math.sin` holds 2,257 IR nodes and one with three holds 6,741, so a call is about 2,240 nodes: 324 assignments, 149 selects, 9 runtime `if` statements and one `raise`. On `neon` the same kernels hold 33 and 45 nodes. So the composed `sin` is not a pure expression, and the function form must carry statements, branches and a raise.

**Design.**
- *One new expression, `Call`, and one new field, `Kernel.functions`.* A `Function` is a name, typed parameters, local variables, a statement list and a result expression: what `expand` produces today, kept instead of spliced. It is keyed by the operation's resolution key with the numerics scope, and by which arguments are constants, since a constant argument folds a branch.
- *A raise inside a function names the body's own site.* The site table already gives each `raise` a site, and one site serves every call. Whether the error record should also name the calling line (a hidden site argument) is decided while building, by what example 160 and its neighbors assert.
- *What stays spliced.* A body that takes a tile, a struct or a function, or that joins a collective or stores. These follow in L4.
- *The printer.* An internal function that returns a value and is marked for inlining. The report helper of `record.py` is the precedent for an internal function in the module, and no dialect has a header for one yet.
- *The 19 places that learn the node* are listed in the session study (`l2-expansion` in the dev log): the fail-closed ones are `Scalars.value`, the statement lowering, `can_be_invalid`, `strict_operations`, the well-formedness statement match and the IR text, whose grammar goes to version 26. `boundary.EVERY_KIND` and the generic walkers take a new node with no change.
- *Smaller things on the way.* The Metal backend prints the module in `admit` and again in `lower`; `closure_digest` recomputes a body's source closure at every capture; `Module.find` reads and hashes a file at every lookup. Each is a cache of a value already computed.

#### [~] L3. Values in single-assignment form {#ir-values}
Built in the IL copy on 2026-11-26: IL values in structured regions with region arguments for loop-carried values;
today's capture IR is not yet in this form, the bridge converts it.
**Do.** Expressions become values with stored facts (type, effects, validity, space), built once and shared. `validity`, `space`, `numerics` and `signature` read the stored fact. **Check.** Capture time is linear: a kernel with twice the calls takes at most 2.2 times as long, and the nine-call kernel makes under a tenth of today's 785,341 `children` calls.

#### [~] L4. Legalization as rows, a printer that spells {#ir-legalization}
Built in the IL copy on 2026-11-26 for the IL path: rows for NV, Apple and host ranked like `operation.resolve`, ties
refused at registration, and a printer with no dialect branch. Today's printer remains for the fallback path.
**Do.** The lowering decisions inside the printer (`tiles.py`, `reduce_tree.py`, `collectives.py`, `mma.py`, `simdgroup.py`) become rewrites from the planned stage to legal nodes, as rows. **Check.** No branch on a target, a feature or a dtype remains in the printer's modules; the NVVM and AIR text of the examples is unchanged.

#### [ ] L5. Capture without a target {#ir-portable-capture}
**Do.** The portable stage is built with no `Target`. The planner is the first reader of target facts. **Check.** One capture serves `apple_m4`, `neon` and `sm_89` for the examples (captures are counted), and the second cache level stores it once.

#### [ ] L6. A third dialect as the proof {#ir-third-dialect}
**Do.** When there is hardware to gate it on, SPIR-V or AMDGPU through the generators llvmlite already carries (route.md). **Check.** The diff touches a `Target`, a `Dialect`, rows and a `krn.lang` module, and no file of capture or the planner.

### The method: small passes between named languages, and a ledger of what each rule touched {#ir-method .contract}
**Owner question, 2026-11-16: "is there a scientific and proper way to build this IR compilation so that we are sure somewhat of what is the core of the idea and how to understand what one change could affect. Should we use other python libs and tools to make this more powerful like LARK or something else?"**

**Answer.** Yes, and it is a discipline more than a library. The method is the nanopass one (Keep and Dybvig, ICFP 2013, reference 568): many small passes, each from one precisely defined intermediate language to the next, each language stated as what it adds to or removes from the one before, and every pass's output checked against its output language. krn already has the mechanism and does not use it: `AdapterPass` declares the kinds it `accepts` and `produces`, and `boundary.lower` checks both sides of every pass and keeps a ledger of effects, but only two passes exist and both accept every kind.

**Four parts.**
1. *The core, written down.* The kinds legal at the last stage are the core of krn: scalar values, loads and stores, loops and branches, a raise, and the cooperation model (coordinates, a barrier, a group collective, an atomic). Everything else is a derived form, defined by its lowering into the core: the twenty tile kinds, the asynchronous copies, the declared reductions. One page states the core's meaning in words and lists each derived form with its rule. That page is the answer to "what is the core of the idea", and the three stages are its chapters.
2. *One pass, one kind.* Each lowering of L4 removes one kind or one family, and says so in `accepts` and `produces`. The boundary then proves on every kernel that the kind is gone and that no effect, span or guarantee was lost. A change to a pass can reach only the kernels that hold a kind it accepts.
3. *A ledger answers "what does this change affect".* Every compile records, for a kernel: the example, the target, the kinds it holds, the rules and operation rows that fired (`Kernel.routes` records the rows already), and the digest of each stage's text. It is one table, read with `mb data query`. Before a change, a query lists the examples a rule fires in, which are the ones to rerun; after it, the digests say which texts moved, and they must be exactly those. The census and the text gate of 2026-11-16 are its first two columns.
4. *Evidence for a rule, by strength.* The boundary check (structure). The text gate (nothing else moved). The device result against an independent reference, as today. And for integer and bit rules a proof: an SMT solver decides whether a rule's two sides are equal for every input, as Alive does for LLVM's peephole rules (reference 569). The first candidates are the 24 direct and 68 composed packed-word functions that #math-fast-split classifies "by inspection". Float rules stay measured, exhaustively where the function is unary. An interpreter of the IR as an oracle stays ruled out (decision of 2026-11-13).

**Libraries, weighed.**
| Tool | What it would do here | Verdict |
|---|---|---|
| Lark (a parser generator in Python) | Parse a grammar we own. The kernel language is Python and `ast` parses it, so the only candidate is the IR text: `_internals/irtext.py` is 1,552 lines, 1,035 of them a hand-written reader, and no file of `src`, `tests`, `examples` or `docs` calls it today. | First decide whether the text lives (the ledger and the stage dumps want it). If it does, try a Lark grammar that is also the source of `docs/ir-grammar.md`, as a development dependency or as a generated standalone parser, measured by lines and by a round trip of the 602 census kernels. Not for anything else. |
| z3 | Proofs of integer and bit rewrite rules. | Yes, development only. |
| Python's `match` on the `@node` classes | The notation of a rewrite rule. | Yes, no library. |
| DuckDB through `mb data query` | The ledger. | Yes, the house engine. |
| Hypothesis | Kernels generated from expression trees (#routes-plan step 1). | Yes, already a dependency. |
| egglog (equality saturation) | Searches the order of rewrites. | Not now: krn's rules do not compete yet. |
| xDSL, MLIR | A generic IR framework. | Measured and declined above. |

#### [ ] M1. The core page and the derived forms {#ir-core-page}
**Do.** `docs/ir-core.md`: the core kinds with their meaning, and one row a derived kind with the rule that lowers it, generated in part from the node classes so it cannot drift. **Check.** Every class of `compiler/ir.py` is in exactly one of the two lists, and a new class that is in neither fails the docs build.

#### [ ] M2. The compile ledger {#ir-ledger}
**Do.** The census and the text gate as one tool that writes a table a run: example, kernel, target, kinds, rows fired, a digest a stage. **Check.** Removing the lowering of one tile kind by hand makes a query name exactly the examples the text gate then reports as changed.

#### [ ] M3. Proofs of the packed-word rules {#ir-rule-proofs}
**Do.** Each direct and composed packed-word function stated as an equality of two bit-vector expressions and decided by z3, in a development script. **Check.** The 24 and the 68 are proven or a counterexample is printed; the signed average's tie rule, already suspected, is the first test of the method.

#### [~] M4. The IR text: keep it or drop it {#ir-text-fate}
Owner, 2026-11-16: "Yes, let's use lark and drop our custom solutions. Look for more of these opportunities." So the text stays and its reader becomes a Lark grammar. Baseline taken the same day over the 905 kernels the working examples lower: 519 print and read back identically, 376 cannot be printed at all (a returned array has no textual form in grammar 25), 7 change on a round trip and 3 do not parse. `lark>=1.3.1` joined krn's `dev` extra. Built 2026-11-16: `irtext.lark` (146 lines, LALR) and a top-down reader replace the hand-written tokenizer and parser, and `irtext.py` went from 1,552 lines to 1,247, so 159 lines fewer in all. Gates met: the 519 corpus texts still read back and print identically and the same 7 still differ; ruff, pyrefly and ty are clean on the file; of 713 mutated texts the two readers agree on 711 (the new one refuses `keepdims=` with a word that is not a truth value, which the old one read as false). The cost: reading the corpus takes 2.5 s against 0.63 s, about three times slower once the grammar is built, off any launch path. Changed: a syntax error now reads "unexpected `token`" where the old reader said what it expected. Second reader pending. Open after it: the printer's gap for returned arrays, then the grammar file as the source of `docs/ir-grammar.md`. A read-only survey of other hand-written machinery a library could replace runs beside it; its ranked list is weighed before anything is replaced.
**Do.** If the ledger and the stage dumps use the text, a grammar file as the one source of the reader and of `docs/ir-grammar.md`; if they do not, delete 1,552 lines. **Check.** Either the 602 census kernels round-trip through the generated reader, or nothing imports the module and it is gone.

M1 and M2 come before L4, since they are its instruments; M3 runs beside it; M4 is decided with M2.

### What is not known {#ir-levels-open}
- The cost of L3 in capture, which is 8,445 lines that build trees. It may need to be done function by function behind the L0 verifiers.
- Whether structured regions are enough for the exception regions of `errors.md`, which use dispatch blocks today.
- The readers left these unread: xDSL's rewrite interface, Slang's legalization passes, the Halide and Futhark sources, and how numba-cuda-mlir gets from MLIR to PTX. None changes the answer; each is worth a read before L4.

### The planned stage as an explicit language (owner, 2026-11-26)
"Just like CUDA Python, we should introduce an intermediate language that is more verbose than the user-facing
language. The krn that the user is going to write is going to be very simple, but then it compiles to a more
down-to-earth syntax that has the constants, that has the for loops, that has everything built in there, so that
everything looks more or less like single program, multiple threads ... so that the tile-based programming and
SIMT-based programming are compatible in the same kernel."

That is stage 2 of this design, written as text. What follows from it:
- The surface keeps no `Const`: in single-assignment values (L3), a value with one literal definition is a constant,
  and the planned text prints each constant with its reason (W3, owner, 2026-11-22).
- Target facts are read from the portable stage to the planned one. A primitive's vendor instruction is a
  legalization row from the planned stage to the legal one (L4). That is where #specialization-kernels' smallest
  unit lives.
- A tile operation plans into a lane's loops and explicit staging. A SIMT kernel is already in that form, so the two
  mix in one kernel.
- The IR text (M4) is kept, with a grammar.

A read-only study maps today's IR onto the three stages and writes the planned text by hand for gelu, softmax, the
cumsum scan and the matmul (session `/tmp/krn/spec/il/`). The specialization build is paused until the stages are
decided.

The build began on 2026-11-26 ("build this as fast as possible ... then we run and iterate"). The spec is
`/tmp/krn/il/SPEC.md`, the roles and roster are beside it, and the work happens in the copy `/tmp/krn-il/krn.py`, to
be merged back by the manager. The IL is the package `krn._internals.il`: a bridge from today's captured IR, then
four passes (constants, tiles, collectives, matrix) into the planned stage, legalization rows into the legal stage,
and a printer to NVVM, AIR and HOST text. A kernel the bridge or a pass cannot take yet falls back to today's path,
and `explain()` names the path; the fallback goes when every example takes the IL path. Twelve builders and critics
and four example writers work in parallel; the examples drop `Const` where W3 infers it and hand dispatch where a
`specialize` helper takes it.

### State, 2026-11-28: built, merged into the tree's working copy, tested in five rounds {#ir-levels-state}
- **Built** as `krn._internals.il`, first in `/tmp/krn-il/krn.py`, merged into the tree's working copy on 2026-11-27
  (uncommitted), and carried by both copies since:
  - single-assignment values, regions with loop levels, and verifiers for the portable, planned and legal stages
    (L0 and L3);
  - a text printer that needs no lark and a parser that does (the IR text of M4, kept as a grammar);
  - a bridge from today's captured IR, with portable `Scan`, `Reverse`, `Call` and `Function` in `compiler/ir.py`;
  - passes into the planned stage: constants with provenance; pairs (online softmax, Welford); chunks (long rows into
    phases with workspaces, rows loops on the grid); matrix (staging and a portable mma, or the fma fold); tiles
    (per-element evaluation, vector access, pairwise trees, per-element failure); collectives (block reduce, scan and
    vote, one-instruction collectives kept whole);
  - legalization rows for NV, Apple and host, with `il.Dispatches` for multi-launch plans (L4);
  - a printer to NVVM, AIR and HOST that reuses today's spellings.
- **Not yet:**
  - L2 is partial: `Call` and `Function` exist, but capture still splices bodies;
  - L5: capture still reads the target;
  - L6: no third dialect yet;
  - the fallback to today's path remains, and goes when every example takes the IL path. The census of 2026-11-28
    (the conv copy, coverage with a `fallback` context around each backend's `lower`, every leaderboard krn version at
    small and the 311 typing, group, ein and library device tests on the M4 Pro): the IL path takes 344 of 349
    leaderboard builds (98.6%) and 1,138 of 1,183 test builds (96%). The rest fall back on `Blocked` (28), `tile.pad`
    (8), `Try` (4), `FromFragment` (3), `Relayout` (2), `Conv` (2), one `for` form and Apple's `warp.ballot` and
    `warp.any` (2). Of the 20,177 lines that ran, 1,778 ran only on the fallback, in modules of about 66k tokens that
    run nothing else (`nvvm/tiles.py` 31k, `distribute`, `regions`, `statements`, `reduce_tree`, `boxes`, `memory`,
    `collectives`, `compiler/matrix`, `compiler/lanes`); the CUDA-only parts of the old printers add to that.
- **Tested** on apple_m4 and neon in five rounds against the tree. Regressions went 189, 42, 42, 14, each fixed. Round 5:
  census 216 of 217, kbench small 46 of 46 correct with 45 folders all on the IL path, kbench mid every folder correct;
  matmul as fast as today's path or up to 3.7x faster.
- **The verifier's uniformity rule for loads** (window 5, the manager's copy `/tmp/krn-mgr`): a load is alike in every
  thread of a block when the threads share its pointer and index and it reads a block-shared array a barrier separates
  from its stores, or global memory no operation of its grid-barrier segment writes, before or after it, in any block.
  The kernel's workspaces are tracked one by one, since they alias nothing; the rest of global memory is one key, and a
  store through a pointer the analysis cannot follow may write every key. So a phase that reads back what earlier
  phases left in a workspace may test it in a check, which a cut softmax or layer norm row does (its empty-row check).
- **The team and its records:** a team of builders, critics and example writers, then a test phase; after round 5 the
  manager works alone, with Haiku agents for criticism and checks only. The spec, rulings and tracker are in
  `/tmp/krn/il/` (SPEC.md, TASKS.md, TEST.md); results are in `/tmp/krn/il/test/r1` to `r5`.

### Decisions
Accepted by the owner on 2026-11-16 ("I agree to all points").
1. **Three stages of one IR, no vendor or architecture language.** Recommended.
2. **L2 next after C1, before the declared reductions.** Recommended, for the measured 200 to 270 ms a call.
3. **No dependency on xDSL or MLIR.** Recommended.
