## [~] A pipeline that can be read, diffed and bisected {#pipeline-debugging}

Asked by the owner on 2026-11-29: "We need to improve debugger and profiler instead of trial and error" and "study the
compiler carefully and latest research on this kind of compilation to find better structures ... maybe finding ways to
breakdown and debug the compilation carefully." This page is that study (a subagent read krn's pipeline and the
sources named below; what it could not open is marked *unread*) and the order to build it in.

### What is wrong today (read in the code)

1. The pipeline is one hard-coded tuple in `_internals/launch/il_path.py::_run`: the bridge, then `ConstantsPass`,
   `PairPass`, `ChunkPass`, `MatrixPass`, `TilesPass`, `CollectivesPass`, one verify at the end, then `legalize`.
   Before 2026-11-29 nothing ran between the passes: no dump, no check, no timing.
2. A decision is made in up to three places. Capture builds lowered nodes (`HeldLoad`, `RingRead`, `CopyIssue`), the
   tiles pass decides again where a tile lives, and the printer acts. That is how a hoist of loads made at capture was
   moved back by the tiles pass, and how `stages=3` lowered to a synchronous ring with nothing saying so.
3. `Decision` records are free text, and a pass that does not fire writes nothing, so a test cannot assert that an
   optimization ran, and its absence is invisible.
4. A `Refusal` in any pass sends the kernel to the old printer, `_internals/nvvm/` (11,020 lines), which is why two
   paths coexist. Nobody counted how often.
5. `compiler/capture.py` is 10,124 lines and `il/passes/tiles.py` 2,202: analysis, decision and rewrite of the tiles
   pass are three phases with no seam to look through.

### Built on 2026-11-29

- **The IL after every step** (`_internals/il/steps.py`, `krn.configure(**{"debug.keep": frozenset({"steps"})})`). Each step that changed the kernel
  writes `NN-<step>.il` under `<dump dir>/<kernel>.steps/`, and `steps.txt` lists every step with its milliseconds,
  whether it changed the kernel, and the refusal that ended the pipeline. Two files diff to one pass's work. First
  use: a kernel with a `float` parameter failed in the verifier on every device; `00-bridge.il` showed the parameter
  typed `float` (the Python number) in one read, and the fix was 2 lines.
- **Nsight Compute as data** (`krn.profile.providers.nv.nsight.counters(program, *arguments)`): one record a kernel
  launch with duration, executed instructions, warp cycles an instruction, L1 and L2 hit rates, occupancy and
  threads. It finds the standalone install on silo and needs no root.
- **Fallbacks counted** with the step dump over krn's leaderboard kernels at the small size on the RTX 5080: see
  "The old printer" below.

### What others do (sources the study opened)

| System | What to take | Source |
|---|---|---|
| MLIR pass manager | Named passes; IR printed after each pass, only when it changed, one file a pass; pass statistics and timing; a crash reproducer of pipeline plus input | https://mlir.llvm.org/docs/PassManagement/ |
| LLVM opt-bisect | Every skippable pass invocation has an index; a binary search over a limit names the pass that broke or slowed a function | https://llvm.org/docs/OptBisect.html |
| LLVM remarks | Three kinds: passed, missed (with the reason), analysis; each with pass, name and arguments; tools diff two sets | https://llvm.org/docs/Remarks.html |
| Triton's NVIDIA backend | Four named stages; software pipelining as several small passes (`assign_latencies`, `schedule_loops`, `pipeline`, `coalesce_async_copy`, `prefetch`); `num_stages` is a knob handed to passes; a stage's IR can be replaced by an edited file | https://github.com/triton-lang/triton/blob/main/third_party/nvidia/backend/compiler.py |
| MLIR transform dialect | A schedule is a checked object apart from the code it changes; a transform fails before it mutates | https://mlir.llvm.org/docs/Dialects/Transform/ |
| Helion | The performance configuration is one printed object applied at the last step | https://pytorch.org/blog/helion/ |
| Exo 2 | Scheduling from a few trusted primitives, with cursors into code (abstract only) | https://arxiv.org/abs/2411.07211 |

*Unread* by the study: TVM's schedule trace, nanopass papers, Triton's pipeliner internals, anything on Metal's
compiler, cuTile, CuTe DSL, Mojo, Halide, Tiramisu.

### Order

1. [x] Dump the IL after each step, with timing and change detection (above).
2. [~] **Verify after each pass.** Built as a record: with the step dump on, each step's line carries the number of
   problems its stage's verifier finds and `NN-<step>.problems` lists them. Still to do: raise on them in tests
   (`KRN_DEBUG_VERIFY=each`), once each pass declares what it may leave for a later pass.
3. [ ] **Remarks in place of free text**: `Decision` becomes a record with a kind (passed, missed, analysis), a name
   from an enum (`COPY_ASYNC`, `LOADS_AHEAD`, `TILE_IN_REGISTERS`, `TILE_IN_SHARED`, `VECTOR_LOAD`, `WHOLE_RUN`) and
   arguments. A rejected candidate writes a missed remark with its reason. `explain()` prints them by pass, and a
   test asserts `fired(Remark.LOADS_AHEAD)`. The 19 `Decision(` sites are the work. The staged ring of M1 would have
   shown `missed copy_async` on its first day.
4. [ ] **Bisect**: a limit on the number of pass invocations run (`KRN_DEBUG_BISECT=N`), and
   `krn.debug.bisect(kernel, good=...)` that searches it for a predicate (the result is right, or the time is under a
   bound) and prints the pass.
5. [~] **One place for a lowering decision**: a placement attribute on the op (registers, table, shared, recompute;
   route copy-async, load-store, direct; stages) that one pass writes, later passes only read, and the verifier
   checks. `tiles.py` splits along its existing seam into a placement pass (`Plan`) and a lowering pass (`Lowering`).
   Done for staging (`2828988`, 2026-11-30): capture says "this loop wants 3 stages" and builds no ring; the matrix
   pass builds it and the capture's ring statements are deleted. Open: the placement of tiles.
6. [ ] **IR-text tests a pass**: the IL has a parser and a printer already (`il/parse.py`, `il/text.py`; no test uses
   the parser today). One small `.il` file a behavior, run through one pass and compared.
7. [ ] **A fuzzer of small kernels** with the CPU as the oracle, once 2 and 4 exist, so a failure names its pass.

### The old printer {#old-printer}

It can be deleted when no kernel of the leaderboard, the tests and the examples falls back to it. The count comes
from the step dump (`grep -l '^refused' <dump>/*/steps.txt`), grouped by the refusal's text; each group is one piece
of IL work. The numbers of the first count are in the State section of the roadmap's front page.

### The IL's generality {#il-generality}

Asked by the owner on 2026-12-09: "We need to measure to find the answer. Do you think we need to redesign krn to
allow for more flexibility and generality in its IL?"

Measured that day:
- **What the IL refuses.** The 16 runnable examples in `examples/planned` on the M4 Pro:
  - 13 are refused by a form the IL cannot state: exception regions 3, collectives over a run-time subset of lanes 3,
    elements below a byte (no pointer of their own) 2, user block templates 2, and a name rebound to a tile of
    another shape 1;
  - 2 attention examples run and are wrong (leaderboard-bugs.md);
  - 2 now run.
- **What the closed vocabularies leave out:**
  - `Space` has global, shared, local and constant, and no tensor memory or cluster-shared memory;
  - `Level` has grid, block, group, elements and serial, and no warp roles or cluster;
  - `TileLayout` has cyclic, blocked and fragment, and no swizzle;
  - asynchronous work exists only as NVIDIA operations of the legal stage (`NVCpAsync`, `NVMbarrier*`,
    `NVBulkLoad`) and as lowered nodes capture builds (`HeldLoad`, `RingRead`, `CopyIssue`), so a schedule is
    decided in capture, the tiles pass and the printer.
- **The open items of features-behind.md** that need a new IL form rather than pass work: 13, 43, 48, 49, 55, 56, 57
  and 58.
- **The tensor memory probes** (docs/tmem-study.md): moving one statement past a product's wait doubled the time of
  a hand-placed attention, so the order a writer chose must not decide a tile's live range.

The direction proposed, which waits for the owner: open the vocabulary, keep the IL.
1. Asynchronous values in the portable stage: a copy, a product or an arrival returns a token that a wait consumes,
   and one scheduling pass decides stages, barriers and live ranges.
2. Memory places and tile distributions as data that `krn.hw` declares for each device, not enums.
3. Elements below a byte with packed pointers.
4. Masked groups, then regions (exceptions, templates).

The values, regions, stages, verifier and step dumps stay.

Begun on 2026-12-09, after the owner's "Let's work deeply in making the IL more flexible and trying on the multiple
different systems if we can":
- [~] **Item 4, masked groups.** `Shuffle` and a group `Barrier` take an optional run-time `mask`, the lanes of a tile
  of a cooperative group narrower than the warp; the bridge passes it instead of refusing (`_members`), the verifier
  checks it is an integer, NVIDIA's `shfl.sync` and `bar.warp.sync` take it, and Metal's simdgroup barrier, which
  waits for all 32 lanes, refuses it by name as `warp.sync`. Examples 430, 440 and 450 pass on the M4 Pro, the RTX
  4090, the RTX 5080, the GB10 and the Thor. Regions (exceptions, templates) are not begun.
- [~] **Item 3, elements below a byte.** A `Load` through a pointer to packed elements (`Dtype.sub_byte`) yields one
  element as its `widened` type, and the shared printer (`Access.load_packed`) reads it as a byte, a shift and a mask,
  for NVIDIA, Apple and the host at once. Examples 196 and 197 pass on the same five devices and the CPU. Stores,
  tiles and atomics of packed elements stay refused by name; `nvvm/memory.py` still keeps the old printer's copy of
  the reader.
- [ ] **Item 5, memory order.** `Atomic` has a scope and no order, so no acquire, release or fence can be stated, and a
  single-pass scan with look-back across blocks cannot be written; `scan_chunk_folds` scans an array in several
  launches.

**The lost cells by the construct the leader uses** (the GH200 GPU, boards 10 to 19 against board 9's competitors,
`tests/hardware/board_share.py`: 1,451 of 1,626 cells held, 89.2%; 175 lost). The constructs come from reading each
leader's code and krn's; which of them causes each gap is not measured yet:

| Family | Lost | Leader | What the leader uses that krn's IL cannot state | Item |
| --- | --- | --- | --- | --- |
| Pipelines and attention: M1_async_copy_pipeline 21, flash_decode 13, flash_prefill 11, projected prefill 19 | 64 | Triton, FlashAttention | cp.async or TMA rings into asynchronous warpgroup products, 64 to 128-row tiles; krn reads ahead in registers and multiplies 16 by 16 tiles (`lib/attention.py`), M1 in 8 by 8 | 1, 2 |
| Row reductions: log_softmax 11, softmax 8, l1 and l2 norm 6, group and instance norm 4, N3 2 | 31 | torch | not read yet | ? |
| Convolution and pooling: pooling 1-D to 3-D 13, convolutions 23 | 36 | torch, cuDNN, Triton | not read yet | ? |
| Scans across blocks: GM_02 7, L1_093 5, cumprod 3, cumsum 6 | 21 | torch (CUB), Triton | one pass with look-back across blocks, which needs acquire and release | 5 |
| Products: batched 7, f64 4, 2:4 sparse 2, four others | 17 | nvmath, torch | the f64 and sparse matrix instructions (DMMA, `mma.sp` with its metadata operand) | 2 |
| Others: H2_crc32 3, C2_block_handoff 2, GM_07_transpose 1 | 6 | torch | not read yet | ? |

The first family measured, M1_async_copy_pipeline (`tests/hardware/m1_tile_step.py`, bfloat16 rows of 1,024 columns,
the M4 Pro, 2026-12-09). On the GH200 krn reads 305 GB/s at a million rows, Triton 3.4 TB/s, torch 390 GB/s. On the
M4 Pro krn's 8 by 8 step reads 12 GB/s and a 128-column step in registers 18 GB/s, so the tile shape is not the cause.
The planned and legal IL of both (`debug.keep` steps) hold no barrier in the loop, and every element is a guarded
scalar two-byte load: the tiles pass distributes the tile cyclically (lane l holds l, l + 128, ...), so a lane's
elements are never adjacent, and `in_registers` checks each element where `vector_store` checks the tile once and moves
runs of consecutive elements as one access. The loop is also marked `pipelined, stages = 0, fit = false`. A kernel
cannot ask for another layout (`relayout` is refused as a planned-stage decision). The construct this needs is item 2's:
a distribution that is data, here cyclic over runs of `w` consecutive elements, which a register-kept load reads with one
vector access and one check per tile. It changes the positions every consumer of a tile reads, so it lands with the
device suite on each card. The asynchronous copy (item 1) comes after it, measured the same way.

### Not to copy

MLIR, PDL or the transform dialect as software (krn has no C++ toolchain and writes none); xDSL as a dependency (a
rewrite of the IL for no gain); translation validation with a solver (tile operations with reduction orders and
floats are the wrong fit; running each pass's output on the CPU gives most of it); equality saturation for placement
(the hard part is the cost model under register and shared-memory limits); a user-facing schedule language beside
the kernel language.

### A Triton or C backend {#other-backends}

Asked by the owner on 2026-11-29: "Maybe we should just have a triton backend then? Triton or C could beat NVVM?"

- **The count** (the board's rows, largest size both ran, steady series). RTX 5080: krn's written kernel is faster
  than Triton in 45 of 92 cells and slower in 47, a geometric mean of 1.05 times Triton's
  speed; with krn's library row, 57 of 102 faster and 11 behind (1.20 times). RTX 4090: 27 of 50 faster and 13
  behind (1.17 times); with the library row, 38 of 56 and none behind (1.41 times). Triton has no row in the other
  two thirds of the cells: fp8, fp4, the block-scaled types, bfloat16 in places, and every problem below a tile.
- **Where krn's written kernel loses**: dense products (the square product 9.1 times, the transposed one 5.9, the
  attention 8.4), the layer norm (1.6 to 1.8), convolutions (1.5 to 2.1), M1's ring (3.5 before today's change).
  These are scheduling: software pipelining with asynchronous copies, tile shapes, several reductions in one pass.
- **The code generator is not the difference.** CUDA C++ compiles through NVVM, the same library krn calls, so C
  cannot beat NVVM; it is NVVM. Triton emits LLVM IR and uses LLVM's own NVPTX back end, then `ptxas`, as krn's PTX
  goes through `ptxas`. What Triton has that krn lacks is the passes before code generation.
- **So**: no Triton back end. It would cover a third of the cells, drop the types and the Apple GPU that are krn's
  reason to exist, and add torch as a dependency. Port the structure of its pipeliner instead (item 1 of
  [features-behind.md](../05-profiling/features-behind.md)), as its own small passes (step 5 above).
- **One experiment worth its cost**: print one krn kernel's LLVM IR through llvmlite's NVPTX target beside libNVVM
  and time both. It settles whether the back end matters at all with a measurement, in an afternoon.
