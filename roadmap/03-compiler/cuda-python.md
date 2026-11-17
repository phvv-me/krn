## [~] cuda-python backend {#cuda-python}
Gate: krn's examples run unchanged through `krn.configure(backend="cuda-python")` on crimson GPU 1 (RTX 3090) and pedro-cvlab (RTX 4090), with no C or C++ written or emitted anywhere (route.md, owner 2026-11-06).

The backend contract, the NVVM printer, the runtime ported from patos.cuda, and the retirement of the C-family renderers. Order: the trials and #backend-abc first. #nvvm-printer and #cuda-python-runtime then run side by side, followed by #cuda-python-backend, #cuda-python-libraries, #cuda-python-examples and finally #cuda-python-retire. Device-free checks run on the Mac: llvmlite parses and verifies the printed NVVM text, and fake streams stand in for the runtime. The device rows of every task run in the manager's hardware rounds through `tests._internals.hardware_run`.

### [~] NVVM trial {#cuda-python-trial}
Refs: 1

**Do.** Decide whether NVVM IR text compiled by `cuda.core.Program(code, "nvvm")` can carry krn's NVIDIA backend on sm_86 and sm_89, and with which dialect and options. The manager runs this as trial B1 of /tmp/krn/reroute/backends.md.

**Needs.** crimson GPU 1 and pedro-cvlab; an environment with cuda-core, cuda-bindings and nvidia-nvvm; hand-written NVVM text for the affine, row-reduction and transpose kernels; semantic probes for `nsw`, `-prec-div`, FTZ and `-fma`.

**Deliver.** evidence/krn/trial-nvvm/REPORT.md in the lake. Per host and kernel, it records the options, acceptance or the verbatim refusal, the cold, edited and cached compile times, the kernel time and an exact match. It also holds the probe table and the verdict.

**Check.** The report names one dialect and option set that compiles and matches NumPy exactly on both cards, or it names the blocker and the workaround it measured (NVVM at compute_80 to PTX, then the Linker).

### [~] CuTe DSL trial {#cuda-python-cute-trial}
Refs: 1

**Do.** Try CuTe DSL (nvidia-cutlass-dsl), part of the cuda-python stack (owner, 2026-11-06), on the affine kernel and a small tiled transpose, and decide whether it becomes a second NVIDIA backend for tile kernels.

**Deliver.** A CuTe table in the same report: arch support on sm_86 and sm_89, compile and cold-start times, correctness, and what it needs (wheels, driver, license).

**Check.** The report says yes or no to a CuTe backend task, with its reason.

### [~] cuTile trial {#cuda-python-cutile-trial}
Refs: 1

**Do.** Try cuTile Python (`cuda-tile`, NVIDIA's tile model compiled to CUDA Tile IR) on the affine kernel, a tiled transpose and one small f16 matrix-product tile with an f32 accumulator, on sm_86 and sm_89. Decide whether it becomes a tile backend. The manager runs it with #cuda-python-cute-trial.

**Deliver.** A cuTile table in the same report: arch support, compile and cold-start times, correctness against NumPy, kernel time next to the NVVM path, and what it needs (wheels, driver, license).

**Check.** The report says yes or no to a cuTile backend, with its reason.

### [~] Triton trial {#cuda-python-triton-trial}
Refs: 1

**Do.** Try Triton with its TLX extensions (Triton Low-level Extensions: explicit shared and tensor memory, warp-specialized async tasks, barriers, async TMA and MMA; enabled by default in Triton releases since PyTorch-Triton 3.7) on the affine kernel, a tiled transpose and one small f16 matrix-product tile with an f32 accumulator, on sm_86 and sm_89. Decide whether Triton becomes krn's first tile backend (owner, 2026-11-06, after Meta's TLX jagged flash attention matched or beat the CuTe DSL FlashAttention-4 on B200 with a third of the code). The manager runs it with the other trials.

**Deliver.** A Triton table in the same report:
- the installed version, and whether the TLX ops import;
- compile and cold-start times;
- correctness against NumPy, with `dot` pinned to an explicit input precision (never the TF32 default);
- kernel time next to the NVVM path;
- what it needs (wheels, driver, license).

TLX's warp-specialized kernels wait for Hopper or datacenter Blackwell time, since our cards have no `wgmma` or tensor memory (the RTX 5080 does have TMA, `cp.async.bulk.tensor` needs only sm_90 or newer, plus clusters and cluster launch control; corrected 2026-11-12 from the CUDA 13.4 and 13.5 study, `15-backends-bindings/cuda-13-4-5.md`).

**Check.** The report says yes or no to a Triton backend, with its reason.

State, 2026-11-13: tried on 2026-11-06 (no TLX in the triton 3.7.1 to 3.9.0 wheels). Looked again on 2026-11-13: PyPI now has `fbtriton`, Meta's fork with TLX, and a standalone uTLX for upstream Triton exists, so the blocker of #backend-tile-triton and #compiler-plugin-admission is gone. Open: the trial itself on a card (Linux only), which waits for the lake drive.

### [~] Backend contract {#backend-abc}
Depends: #backend-scope-snapshot

**Do.** Make backends pluggable: an abstract `krn.Backend` on patos's `Registry`, chosen with `krn.configure(backend=name)`, with the emulator registered as the first concrete backend. The examples' public API does not change.

**Needs.** `patos.Registry` (`find`, `first_available`, `is_available`, entry points); `runtime/settings.py` (`Settings`, `configure`); the scoped snapshot of #backend-scope-snapshot; the current per-target dispatch in `compiler/lower.py`, the runtime's `match` on targets and `runtime/api.py`; `emulator/emulate.py`.

**Deliver.**
- `krn.Backend(Registry, ABC)` in the public `krn.backends` module, one class per module, with these members:
  - `name` (a ClassVar, kebab-case);
  - `available()`, a classmethod;
  - `targets() -> frozenset[Target]`;
  - `admit(kernel, target) -> None`, which raises krn's explained `CompileError`;
  - `lower(kernel, target) -> Lowered`;
  - `compile(lowered) -> Artifact`;
  - `launch(artifact, arguments, geometry, stream) -> Completion`.
- `Lowered` and `Artifact` are frozen dataclasses. An artifact is keyed by the content hash of the lowered text and the options.
- A `backend` setting in `Settings`. `configure(backend=name)` resolves with `Backend.find(name)`; an unknown name raises the `KeyError` that lists the known backends.
- The default is `Backend.first_available()` over backends imported in the order cuda-python, cpu, emulator. Optional backends register through the `krn.backends` entry-point group.
- `EmulatorBackend` (`name = "emulator"`) wraps the emulator. The current renderers are reached only through backends, so the old `match target` dispatch is gone.

**Check.** `T tests/backends/test_backend.py`:
- `configure(backend="emulator")` runs the affine example on the emulator;
- a nested `configure` restores the outer backend on exit and on an exception;
- an unknown name raises the listing `KeyError`;
- a fake backend registered through an entry point in a temporary distribution is found by name;
- `first_available` skips a backend whose `available()` is false.

The example suite still passes on the Mac.

### [~] NVVM printer {#nvvm-printer}
Depends: #cuda-python-trial #backend-abc

**Do.** Print krn's checked IR as NVVM IR text, in the dialect and with the options #cuda-python-trial settles, so `cuda.core.Program(code, "nvvm")` compiles it. No C or C++ is written.

What the trial settled (2026-11-06; evidence/krn/trial-nvvm; scripts in scratchpad/krn-nvvm-trial/, whose nvvm_ir.py prints both dialects):
- One dialect, the modern one: opaque pointers, the NVPTX target DataLayout (the full string is in scratchpad/krn-nvvm-trial/probe_datalayout_135.py), and `-nvvm-latest`. With libNVVM, nvJitLink and cuda-bindings all at 13.5, which krn pins, it compiles NVVM to PTX to cubin for sm_89 (evidence/krn/trial-nvvm-135). A short DataLayout, or nvJitLink 13.4 reading PTX 9.5, makes it fail. libNVVM 13.2's typed LLVM 7 dialect is not supported.
- llvmlite verifies the printed text as written on the Mac.
- `Program(nvvm)` cannot produce a cubin. Compile to PTX, then turn the PTX into a cubin.
- Never emit LLVM `contract` flags unless FMA is allowed, since they override `-fma=0`.
- Emit `nsw`/`nuw` only where the checks proved no overflow.
- The defaults are `ftz=False` and `prec_div=True`.

**Needs.** `compiler/ir.py` and the checks: Rule 5 deferred checks and `Builder.guard` (errors.md, numerics.md #num-divzero-lowering); the trial report; llvmlite (LLVM 22) for parsing and verifying on the Mac; libdevice from the nvidia-nvvm wheel for math.

**Deliver.** A package `krn._internals.nvvm`, one class per module: a module builder, a function builder, and a type and value table. It is fenced: only the cuda-python backend imports it. It is built in this order, each part with its own tests:

#### [~] Scalars and control flow {#nvvm-scalars}
Exact-width integers and floats as LLVM types. `nsw`/`nuw` appear only where the checks proved no overflow. Casts follow krn's conversion rules. `If`, `For` and `While` become basic blocks; `Select` becomes `select`. Check: for every scalar case row of tests/numerics, the printed module parses and verifies under llvmlite on the Mac, and on a card it matches the emulator exactly.

#### [~] Memory and addressing {#nvvm-memory}
Global, shared and local memory as address spaces 1, 3 and 5. Loads and stores carry krn's alignment. Tile and tensor indexing follows the layout IR. Shared arrays are module globals. Check: the copy, transpose and layout cases parse and verify on the Mac, and match the emulator on a card.

#### [~] Collectives and atomics {#nvvm-collectives}
Thread, block and grid indices use `llvm.nvvm.read.ptx.sreg.*`. `block.sync` uses `llvm.nvvm.barrier0`. Warp shuffles, votes and reductions use `llvm.nvvm.shfl.sync.*` and `vote.sync`. Atomics use `atomicrmw` and `cmpxchg` with the scope and ordering of decision 2 (device scope by default). Check: the group and atomic cases.

#### [~] Checks and error records {#nvvm-errors}
A raise and a failed check write krn's error record through the existing record layout, then take a structured exit to the kernel's return block. Rule 5 deferred checks keep the failed lane running with its stores suppressed. Check: the error cases of tests/exceptions on the emulator and on a card decode to the same events.

#### [~] Math {#nvvm-math}
Transcendentals link libdevice (`__nv_*`). Precise division, FTZ and FMA contraction map to Program options from the numeric settings. Check: the accuracy contract rows of #accuracy-tests on a card.

**Check (parent).** `T tests/nvvm/` passes on the Mac: every case kernel parses and verifies under llvmlite. No module under `krn._internals.nvvm` writes a C or C++ token, which a test that scans the printed text for C-family syntax enforces.

### [~] Tile lowering {#nvvm-tiles}
Depends: #nvvm-printer #tile-lanes

**Do.** Lower tile operations through their lane layouts (#tile-lanes) in the NVVM printer:
- each thread loops over the elements it owns;
- a relayout goes through shared memory or shuffles, with the barrier the IR records;
- when a layout matches the arch's matrix fragments, `dot` and `mma` become `llvm.nvvm.mma.*` with `ldmatrix` and `cp.async`, and `wgmma`, TMA and `tcgen05` follow as intrinsics on the archs that have them.

**Check.** The tiled GEMM (`examples/working/dense/matmul/01_gemm_tiles.py`, the runnable counterpart that `gemm.md` cites; manager, 2026-11-07) and the staged copy (`examples/working/primitives/layouts/02_staged_copy.py`) parse and verify on the Mac in a committed tests/nvvm row, and match the emulator on a card at sm_86, sm_89 and sm_120. Met 2026-11-07: tests/nvvm/test_tile_examples.py verifies both on the Mac, and the 119-row card batch with `tests/cuda_python/test_tile_examples.py` passed 119 of 119 on the RTX 3090 (sm_86, job 2134 on crimson), the RTX 4090 (sm_89, job 1485 on pedro-cvlab) and the RTX 5080 (sm_120, job 145 on silo). Reopened the same day after the tiles review (/tmp/krn-review/queue/tiles-review-1.md): that GEMM folds with fma because its bk=8, so no Check run reached `ldmatrix` and `mma`; Relayout and the fragment nodes are refused; and a softmax block or a Local reduction used directly as a staged operand gives wrong rows. The Check also needs a GEMM configuration that reaches mma (k a multiple of 16) on the three cards, the fragment and relayout lowering, and a row for each of those operand forms. Evidence 2026-11-07, later: the (128,64,16) GEMM reaches ldmatrix and mma, and 132 of 132 card rows pass on sm_86 (crimson job 2141), sm_89 (pedro-cvlab job 1510) and sm_120a (silo job 161); keep_top_k and the layout kernels pass 10 of 10 on the three cards (jobs 2139, 1507, 159); the staged softmax operand rows pass. Accepted 2026-11-07 after tiles review 2 and the full card batch r3 (pedro-cvlab 1554, crimson 2167, silo 203): the ring-ldmatrix and fragment-accumulator GEMMs, the ragged ring GEMM read after poisoned shared memory, the bf16 mma row, keep_top_k, the block maps and the staged-operand rows pass on sm_86, sm_89 and sm_120a; the rows are in the tree and their commit waits for the owner.

### [~] Lane ownership of tiles {#tile-lanes}
Depends: #backend-abc

**Do.** Let one kernel mix tile code and thread code: every tile value in the IR carries a layout that says which lane of its group owns each element, and in which register. This is CuTe's thread-value layout, kept inside krn. It is what #layout-thread-map lacks: tile reads and writes (`Store`, `TileAssign`, `TileLoad` in `compiler/ir.py`) carry no lane ownership today, so no statement links a thread-map exchange to a `Sync`.

**Needs.**
- `compiler/ir.py` and the layout algebra (#layout-algebra);
- #layout-thread-map (bijection, banks, swizzles kept apart from logical strides);
- the lifetime and race checks (`compiler/lifetime.py`, `exits.py`);
- the emulator;
- the examples' tile vocabulary: `block.tile`, `zeros`, `.dot`, `shared_array`, and the staged copy and GEMM examples.

The public API stays the examples' API.

**Deliver.**
- A `Layout` value, a frozen dataclass: logical tile coordinates map to (lane, register) within the owning group (warp or block), with the tile's space. Every tile expression in the IR carries one.
- Defaults are chosen by the compiler per operation: cyclic over the group for elementwise tiles (element = register × L + lane, which coalesces global access; manager, 2026-11-06), the arch's fragment layout for `dot` operands. An explicit layout can be requested where the examples allow it, and is refused with the explained error when the operation cannot use it.
- A fragment view gives each thread the elements it owns as ordinary values, so thread code (warp shuffles, branches, atomics) can work on them. The result re-enters as a tile with the same layout. Choose the name with the surrounding API and list it under decisions.
- A relayout records the barrier or shuffle it needs. The lifetime and race checks use lane ownership, which closes #layout-thread-map's barrier clause.
- The emulator runs fragments exactly.

**Check.** `T tests/frontend/test_tile_lanes.py` on the emulator:
- a tile round-trips through its fragments unchanged;
- a relayout through shared memory carries the barrier the compiler inserts, so the user writes none (manager, 2026-11-07: relayouts are compiler-staged), while a user-written exchange through a `shared_array` with no barrier between one lane's write and another lane's read is refused at capture by the race check, and with `block.sync` it is admitted;
- a top-k kernel works end to end: tile load, per-thread selection on fragments, a warp-shuffle merge, then a tile store. It matches NumPy.

The staged copy example still passes.

### [~] Runtime from patos.cuda {#cuda-python-runtime}
Depends: #backend-abc

**Do.** Port the runtime layers of `patos.cuda` (packages/patos/src/patos/cuda) into krn. CuPy is replaced by cuda.core buffers. Its compile layer is left behind. Plan: /tmp/krn/reroute/patos-port.md (in the lake under evidence/krn/reroute).

**Needs.** The port plan's inventory: runtime, graphs, artifacts and the stream, array and scratch plumbing. Also cuda.core's `Device`, `Stream`, `Event`, `Buffer`, `Program`, `Linker`, `LaunchConfig` and `launch`; DLPack and the CUDA Array Interface; and krn's runtime (`runtime/`, `runtime/completion.py` `Keeper`, the `Stream.keep` ruling of #async-lifetime).

**Deliver.** `krn._internals.cuda`, one class per module and fenced like the printer, with:
- streams and events through `Stream.keep` (#async-lifetime);
- device buffers as `cuda.core` `Buffer` objects that export and import DLPack and the CUDA Array Interface (torch and CuPy arrays come in without a copy, and CuPy is not a dependency);
- graph capture and replay;
- a content-addressed cubin cache on disk;
- the launch path.

No module here imports the compile layer of patos.cuda. The CPU-side `krn.Tensor` APIs reach the runtime only through the backend.

**Check.** `T tests/cuda_python/`: device-free tests with fake streams pass on the Mac. The device rows run on crimson GPU 1 and pedro-cvlab: a round-trip copy, DLPack in and out with torch, a graph replay that keeps its buffers, and a cubin cache hit in a second process.

### [~] cuda-python backend {#cuda-python-backend}
Depends: #nvvm-printer #cuda-python-runtime

**Do.** Register `CudaPythonBackend(Backend)` (`name = "cuda-python"`), which joins the printer and the runtime. It is the default whenever a visible NVIDIA device and the stack are present.

**Deliver.**
- `available()` checks that cuda.core imports and an NVIDIA device is visible.
- Per-arch admission tables for sm_80 and newer, with each refusal explained (feature, arch, why, instead).
- Compile options come from the numeric settings: FTZ, FMA and precise division.
- An artifact cache, and launch through the runtime.

**Check.** On crimson GPU 1 and pedro-cvlab, the affine, reduction and transpose examples run through `krn.configure(backend="cuda-python")` with results identical to the emulator. A kernel using a feature the arch lacks is refused with the explained error.

### [~] Tile backends {#backend-tile}
Depends: #cuda-python-backend #cuda-python-triton-trial #cuda-python-cute-trial #cuda-python-cutile-trial #tile-lanes

**Do.** For each trial that said yes, register a backend that compiles a whole tile-only krn kernel, meaning one with no fragment and no thread-level statement, by translating krn's tile IR into the tool's Python API. A kernel that mixes tile and thread code stays on #cuda-python-backend, because two compilers cannot share registers or shared memory (#backend-mixed-code). Kernels on different backends still share buffers and streams through cuda.core and DLPack.

#### [ ] Triton with TLX {#backend-tile-triton}
Waits until a Triton release that carries TLX is installable. The 2026-11-06 trial found no TLX in the triton 3.7.1 to 3.9.0 wheels, so cuTile goes first (owner, 2026-11-06: "we can try cutile for now since our first focus is CUDA python"). `TritonBackend` (`name = "triton"`):
- it translates tile-only kernels to Triton;
- krn's async vocabulary (`WarpSpecialized`, `PingPong`, `pipelined`, `ring`) maps to TLX async tasks, buffers and barriers where the arch has them;
- `dot` always passes an explicit input precision from krn's numeric settings;
- admission refuses thread-level code and any numeric promise Triton cannot keep, naming each.

Triton also targets AMD and Intel, so this backend can carry tile-only kernels to the deferred vendors before their own backends exist.

#### [~] cuTile {#backend-tile-cutile}
The first tile backend (owner, 2026-11-06). `CuTileBackend` (`name = "cutile"`): translate tile-only kernels to cuTile Python (`cuda-tile`, Apache-2.0; it compiles through NVIDIA's tileiras wheel, Linux only). The trial measured exact results on sm_86 and sm_89, cold compiles of 100 to 400 ms and cached loads of 20 to 37 ms. Admission refuses thread-level code, naming the statement and pointing at `cuda-python`. Build this child first.

#### [~] CuTe DSL {#backend-tile-cute}
`CuteBackend` (`name = "cute"`): translate tile-only kernels to CuTe DSL, using krn's tile layouts as CuTe layouts.

**Check (parent).** On crimson GPU 1 and pedro-cvlab, the GEMM and transpose examples give identical results on the cuda-python backend and on each tile backend. A table in evidence/krn/backend-tile/ records the kernel times. A tile backend stays the default for a kernel shape only where it measures faster than the NVVM path on that card. Everywhere else it is reachable only through `krn.configure(backend=...)`.

### [~] Libraries {#cuda-python-libraries}
Depends: #cuda-python-backend

**Do.** Reach NVIDIA's libraries through the stack: matrix multiplication through nvmath-python (cuBLAS, cuBLASLt), and sort, scan, reduce, histogram and top-k through cuda.compute where krn calls a library today. Library calls keep their operands and workspace through `Stream.keep`.

**Check.** The library tests (tests/lib) pass on a card through the cuda-python backend, with the numeric contract of #checked-opaque-boundary (stated fields).

Triage, 2026-11-12: built, its proof to redo. cuBLASLt matmul (lib_cublaslt.py) and cuSPARSE (lib_cusparse.py 370) both keep operands and workspace; example 620 exits 0 on crimson, pedro-cvlab and silo in the receipts; tests/integration/test_matmul_precision.py exists. The cuda.compute clause is conditional on "where krn calls a library today"…. Next proof: Run example 620 and test_matmul_precision on a card through the default backend (in the round); narrow the item to cuBLASLt and cuSPARSE.

### [~] Examples on NVIDIA {#cuda-python-examples}
Depends: #cuda-python-backend #cuda-python-libraries #nvvm-tiles

**Do.** Run the whole example and test suite on crimson GPU 1 and pedro-cvlab with the cuda-python backend, triage every failure (krn bug, harness, refusal by design), and fix the krn bugs.

**Check.** A hardware round through `tests._internals.hardware_run` has no sticky fault and no unexplained failure. Every refusal names its feature and the arch.

Triage, 2026-11-12: built, its proof to redo. Receipts under /tmp/krn/lanes: round 4 gives 674 passed, 0 failed and 0 sticky faults on crimson and pedro-cvlab; silo gives 674; round 5 gives 472 passed on silo, pedro-cvlab and crimson; 76 of 76 examples exit 0 on crimson, pedro-cvlab and silo. The Check path tests._internals.hardware_run is sta…. Next proof: The 2026-11-12 krn.intrinsics batch has its card runs pending (roadmap State), so a fresh round is needed for the current tree. The check's path tests._internals.hardware_run is stale (tests/helpers/….

### [~] Retire the C route {#cuda-python-retire}
Depends: #cuda-python-examples

**Do.** Delete what route.md removes:
- every renderer that writes C-family source, for the CPU, CUDA, Apple, AMD and Intel targets;
- the C-specific parts of `compiler/emit.py`;
- every C-compiler build step and the runtimes that call it;
- tests, test shims and examples that assert C-family source text.

Git history keeps the tracked files, and the lake keeps table data only, so no code is copied there (owner, 2026-11-06). Delete `patos.cuda` (packages/patos), its `cuda` extra and the mainboard rules and skills that name it, then the dead code the deletions leave behind. Write the last patos.cuda commit SHA into each frozen paper's reproduction note. cutok may break; it is fixed later (owner, 2026-11-06).

**Check.** `T tests/test_no_c_family.py` passes: it fails on any C-family file or C source string in src/, tests/ and examples/. The krn suite passes on the Mac (emulator) and on both NVIDIA hosts. `rg -n "patos\.cuda" packages research krn` finds only frozen notes.

State, 2026-11-13: krn holds no C-family source and no renderer that writes it (`tests/conftest.py` refuses a session that finds any), and nothing imports `patos.cuda`. Open: the deletion of `patos.cuda` itself, which waits on cutok.
