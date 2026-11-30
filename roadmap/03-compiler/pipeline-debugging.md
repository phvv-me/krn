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

- **The IL after every step** (`_internals/il/steps.py`, `KRN_DEBUG_KEEP=steps`). Each step that changed the kernel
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

### Not to copy

MLIR, PDL or the transform dialect as software (krn has no C++ toolchain and writes none); xDSL as a dependency (a
rewrite of the IL for no gain); translation validation with a solver (tile operations with reduction orders and
floats are the wrong fit; running each pass's output on the CPU gives most of it); equality saturation for placement
(the hard part is the cost model under register and shared-memory limits); a user-facing schedule language beside
the kernel language.

### A Triton or C backend {#other-backends}

Asked by the owner on 2026-11-29: "Maybe we should just have a triton backend then? Triton or C could beat NVVM?"

- **The count** (the board's rows, largest size both ran, steady series). RTX 5080: krn's written kernel is faster
  than Triton in 45 of 92 cells, within 1.43 times in 26 and behind in 21, a geometric mean of 1.05 times Triton's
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
