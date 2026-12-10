## [~] IR levels: one IR in three legal stages {#ir-levels}
Depends: #semantic-ir #routes-plan #schedule-stage
Refs: route.md, routes-simplification.md, ../20-foundation-kernels/schedule-and-launch.md

### What krn has today, measured {#ir-levels-today}
- **Levels.** Python source read as `ast` (capture, `compiler/capture.py`, 8,445 lines). The typed IR of `compiler/ir.py` (74 classes, grammar version 25, a tree of expressions and statements). Two passes (`CheckWellFormed`, `CheckCollectives`). The LLVM text printer of `_internals/nvvm` (11,432 lines) with a `Dialect` class a target (`nvvm`, `air`, `host`). Then the vendor compiler (libNVVM to PTX to a cubin, `metal-as` to a metallib, the llvmlite JIT).
- **The two levels hold four jobs.** Capture reads the source, resolves types, expands every operation body, chooses loops and geometry, and reads target facts, since a `Target` exists before capture and its attributes fold into the kernel. So the IR that comes out is already for one target and one schedule. The printer then lowers and spells in one step: `tiles.py` alone is 2,089 lines that decide staging, fragments and reduction trees while writing text.

### What other compilers do {#ir-levels-survey}
Read from each project's sources on 2026-11-16. "Own levels" counts the representations the project defines between the Python function and the borrowed back end.

### The design: three stages of one IR {#ir-levels-design .contract}
A stage is a set of legal nodes with a verifier. A lowering takes a kernel from one stage to the next and names the nodes it removes. The text format prints the stage in its header, and `explain()` can show a kernel at each.
1. **Portable.** What the source says: maps, declared reductions and scans, products, tiles, struct values, calls of operations. No target, no schedule, no lanes. One capture serves every device, so this is what the second cache level stores (#cache-default), and a new target needs no recapture. AdaptiveCpp's first stage is the model.
2. **Planned.** The plan applied (#schedule-stage, step C1): the dispatches, the level of each loop, lanes and groups, memory spaces, barriers, staging, asynchronous copies. It is a machine model common to every GPU and to the CPU (a grid of blocks, groups of lanes, memory a block shares, barriers, atomics), read as numbers from the target (the group width, the shared bytes) with no vendor instruction in it. MLIR's `gpu` dialect and Triton's TTGIR are the models.

### What not to adopt {#ir-levels-not}
- **MLIR itself.** The AIZK note of 2026-11-08 already weighed it: a C++ API, LLVM 23 beside llvmlite's 22, and a second IR. Nothing read today changes that. Its design is what we take.
- **xDSL as a dependency.** It is the Python-native MLIR (Apache-2.0 with the LLVM exception, Python 3.11 to 3.15, a `gpu` dialect and no vendor dialect). Measured here, xDSL 0.76.0 on Python 3.14 on the M4 Pro (`/tmp/krn/xdsl-probe/probe.py`): import 337 ms the first time and 112 ms after, and for each operation 8 us to build, 7 us to verify, 9 us to rewrite and 5.6 us to print. A kernel of 1,000 operations costs about 30 ms to build, verify, rewrite once and print, against 2 to 4 ms for krn's own capture and printing of a small kernel and a cold libNVVM compile of 6 to 12 ms (route.md, trial B1). krn keeps its slotted `@node` values and copies the ideas: an operation declared once with typed operands, one generic verifier, rewrite patterns, and MLIR's textual shape.

### Plan {#ir-levels-plan}
Each step is behavior preserving and holds the gate the route work already uses: the instruction-level IR of the examples and every result unchanged, on both Mac devices and on a card. The steps join the approved order of #schedule-plan, they do not replace it. All of them edit lane C.

#### [~] L0. Stages that can be checked {#ir-stage-verifiers}
Built in the IL copy on 2026-11-26: `verify.portable`, `verify.planned`, `verify.legal` and `verify.dispatches`, with
divergence and shared-memory checks (#ir-levels-state).
**Measured first, 2026-11-16 (`census.py`: every working example run with the kinds at `boundary.lower` recorded; 602 lowered kernels of 194 examples, 403 on `apple_m4` and 195 on `neon`).** (1) The names of the `Intrinsic` nodes that reach a printer are already general: 71 on `apple_m4` (`grid.thread_rank` in 608 uses, `block.index.x`, `warp.shfl_xor`, `libm.exp`, `fast.exp`, `general.saturating_add.i8x4`), and the dialect spells each. So no vendor name is in the IR today, and the legal stage's vendor nodes begin with step L4. (2) Twenty kinds carry a block of lanes as one value (`TileLoad`, `TileStore`, `TileAssign`, `SliceExpr`, `Fill`, `Reduce`, `Accumulate`, `Blocked`, `Local`, `Arange`, `Transpose`, `Pad`, `Reshape`, `Unfold`, `Repeat`, `Conv`, `Relayout`, `FromFragment`, `FragmentRead`, `RingRead`) and are lowered inside the printer: about 120 of the 403 `apple_m4` kernels hold one. They are the whole worklist of L4. (3) The schedule is in capture: `items` loops arrive as arithmetic on `grid.thread_rank`, which is what C1 lifts into the plan. So the two boundaries are known, and this step is only their names: it is built with L1 (the portable boundary) and L4 (the legal one), not as a step of its own.

#### [ ] L1. The plan record {#ir-planned-stage}
This is step C1 of #schedule-plan, unchanged. It defines the boundary between the portable and the planned stage.

#### [~] L2. Operation bodies as functions {#ir-operation-functions}
Partial on 2026-11-26: `Call`, `Function` and `Kernel.functions` are in the IR, the bridge maps them, and the inline
pass expands them for today's path; capture does not emit them yet (held, design in builder-2's handover).
**Do.** A composed body is captured once for its operand types and row into an IR function, and a call site holds a call. The printer emits an internal function with the inline attribute the row asks for. The record of which body a kernel reached (the digest `operation` keeps) is unchanged. **Check.** The six-call `sin` kernel's first launch on `apple_m4` under 350 ms (1,506 today) and within 1.3 times the one-call kernel; results bitwise equal on the examples; the steady time of the fifteen study folders unchanged. Recommended right after C1 and before C2: the math library is growing by composed routes, and every one of them pays this.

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

#### [ ] M1. The core page and the derived forms {#ir-core-page}
**Do.** `docs/ir-core.md`: the core kinds with their meaning, and one row a derived kind with the rule that lowers it, generated in part from the node classes so it cannot drift. **Check.** Every class of `compiler/ir.py` is in exactly one of the two lists, and a new class that is in neither fails the docs build.

#### [ ] M2. The compile ledger {#ir-ledger}
**Do.** The census and the text gate as one tool that writes a table a run: example, kernel, target, kinds, rows fired, a digest a stage. **Check.** Removing the lowering of one tile kind by hand makes a query name exactly the examples the text gate then reports as changed.

#### [ ] M3. Proofs of the packed-word rules {#ir-rule-proofs}
**Do.** Each direct and composed packed-word function stated as an equality of two bit-vector expressions and decided by z3, in a development script. **Check.** The 24 and the 68 are proven or a counterexample is printed; the signed average's tie rule, already suspected, is the first test of the method.

#### [~] M4. The IR text: keep it or drop it {#ir-text-fate}
Owner, 2026-11-16: "Yes, let's use lark and drop our custom solutions. Look for more of these opportunities." So the text stays and its reader becomes a Lark grammar. Baseline taken the same day over the 905 kernels the working examples lower: 519 print and read back identically, 376 cannot be printed at all (a returned array has no textual form in grammar 25), 7 change on a round trip and 3 do not parse. `lark>=1.3.1` joined krn's `dev` extra. Built 2026-11-16: `irtext.lark` (146 lines, LALR) and a top-down reader replace the hand-written tokenizer and parser, and `irtext.py` went from 1,552 lines to 1,247, so 159 lines fewer in all. Gates met: the 519 corpus texts still read back and print identically and the same 7 still differ; ruff, pyrefly and ty are clean on the file; of 713 mutated texts the two readers agree on 711 (the new one refuses `keepdims=` with a word that is not a truth value, which the old one read as false). The cost: reading the corpus takes 2.5 s against 0.63 s, about three times slower once the grammar is built, off any launch path. Changed: a syntax error now reads "unexpected `token`" where the old reader said what it expected. Second reader pending. Open after it: the printer's gap for returned arrays, then the grammar file as the source of `docs/ir-grammar.md`. A read-only survey of other hand-written machinery a library could replace runs beside it; its ranked list is weighed before anything is replaced.

### The next abstractions (owner, 2026-12-01) {#ir-next}
Owner: "How could we improve and organize the design of our compiler further so it is simpler to deal with these
edge cases? Could we further use lark or other libs to reduce our own code or some more advanced pattern here? What is
the abstractions necessary for the IL?"

**Why edge cases pile up, as the scan of 2026-11-30 showed.** `y[:, :] = x[:, :].cumprod(1)` failed at `kb` on every
target because three places each recognize "rows" their own way: `chunks._RowsLoop` needs a rows loop in the source,
`ChunkPass._row` needs a rank-1 tile along axis 0, and `tiles` stages a scan's operand whole. A new form fell between
them, and its fix (`passes/rows.py`) is a fourth. The same holds for op kinds: `tiles.ELEMENTWISE`, `rows.MAPS`,
`chunks.CLONEABLE` and `PURE`, `constants._PURE` and `bridge.CLOSED` are six lists of the same classes, and every new
op must be added to each by hand. Passes also rebuild the same facts (`made`, `readers`, `defs`) each time.

**The abstractions, in order, each a step that keeps the IL text of the examples unchanged (the text gate):**
1. **Traits on the op classes.** `Elementwise`, `Pure`, `Effect`, `Declared` (a reduction or a scan), `OnAxis`,
   `Cloneable`, as class attributes the op declares once; the six lists go, and a pass asks `op.elementwise`. MLIR's
   op traits and interfaces are the model. The smallest step and the one every later step reads.
2. **Shared analyses.** The definition map, the readers of each value, dominance and liveness computed once a kernel
   and cached on it, so a pass reads `uses(kernel)[value]` and nothing rebuilds it.
3. **Rewrite patterns.** A local rewrite (a flip on both sides of a scan, a cast of a cast, a select of constants) is
   a pattern registered on the op it matches, applied by one driver to a fixpoint; passes keep only global planning.
   xDSL's `RewritePattern` and `PatternRewriteWalker` are the design (measured on 2026-11-16 and not taken as a
   dependency; about 200 lines here).
4. **The roles of a tile op's axes.** Each tile op states what each axis is to it: parallel, reduced, scanned or
   gathered (MLIR's `linalg` iterator types). Then two transforms replace the special cases: *distribute* maps the
   parallel axes of any op to the grid and the blocks (the `rows` step, `_RowsLoop` and the rows half of `chunks`
   become one), and *split* cuts a reduced or scanned axis into chunks with partials for any associative combine (the
   phases of `chunks`; MLIR's split reduction).
5. **Layouts as values.** A tile's distribution over blocks, warps, lanes and registers as a linear layout (Triton's
   linear layouts of 2024, CuTe's layouts) in place of the `TileLayout` enum, so a product's operand order, a
   transposing copy and `ldmatrix` read one description.
6. **The plan record (L1)** as the list of transforms applied with their arguments, which `explain()` prints and `.on`
   pins: MLIR's transform dialect, kept as data.

**Libraries.** Lark already reads the IL text (M4); capture reads Python's own `ast`, which Lark would not improve.
Two are worth a measured spike: **egglog** (the successor of egg, with Python bindings) for the algebraic rewrites
of step 3 and for choosing among equal forms by a cost (a reverse scan, a fused map, a conversion's place), and **z3**,
already planned for the packed-word proofs (M3), for the index-width proofs of the 32-bit index arithmetic (order
item 2b: an offset provably below 2**31 from the size class's bounds). Not taken: xDSL as a dependency (8 us an
operation, measured), MLIR itself (C++, a second LLVM), and a polyhedral library (islpy), heavier than the plans need.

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

### State, 2026-11-28: built, merged into the tree's working copy, tested in five rounds {#ir-levels-state}
- **Built** as `krn._internals.il`, first in `/tmp/krn-il/krn.py`, merged into the tree's working copy on 2026-11-27
  (uncommitted), and carried by both copies since:
  - single-assignment values, regions with loop levels, and verifiers for the portable, planned and legal stages
    (L0 and L3);
  - a text printer that needs no lark and a parser that does (the IR text of M4, kept as a grammar);
  - a bridge from today's captured IR, with portable `Scan`, `Reverse`, `Call` and `Function` in `compiler/ir.py`;
  - passes into the planned stage: constants with provenance; pairs (online softmax, Welford); chunks (long rows into
    phases with workspaces, rows loops on the grid); matrix (staging and a portable mma, or the fma fold); tiles

### Decisions
Accepted by the owner on 2026-11-16 ("I agree to all points").
1. **Three stages of one IR, no vendor or architecture language.** Recommended.
2. **L2 next after C1, before the declared reductions.** Recommended, for the measured 200 to 270 ms a call.
3. **No dependency on xDSL or MLIR.** Recommended.
