## [~] cuda-python backend {#cuda-python}
Gate: krn's examples run unchanged through `krn.configure(backend="cuda-python")` on crimson GPU 1 (RTX 3090) and pedro-cvlab (RTX 4090), with no C or C++ written or emitted anywhere (route.md, owner 2026-11-06).

### [~] NVVM trial {#cuda-python-trial}
Refs: 1

### [~] CuTe DSL trial {#cuda-python-cute-trial}
Refs: 1

### [~] cuTile trial {#cuda-python-cutile-trial}
Refs: 1

### [~] Triton trial {#cuda-python-triton-trial}
Refs: 1

### [~] Backend contract {#backend-abc}
Depends: #backend-scope-snapshot

### [~] NVVM printer {#nvvm-printer}
Depends: #cuda-python-trial #backend-abc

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

### [~] Tile lowering {#nvvm-tiles}
Depends: #nvvm-printer #tile-lanes

### [~] Lane ownership of tiles {#tile-lanes}
Depends: #backend-abc

### [~] Runtime from patos.cuda {#cuda-python-runtime}
Depends: #backend-abc

### [~] cuda-python backend {#cuda-python-backend}
Depends: #nvvm-printer #cuda-python-runtime

### [~] Tile backends {#backend-tile}
Depends: #cuda-python-backend #cuda-python-triton-trial #cuda-python-cute-trial #cuda-python-cutile-trial #tile-lanes

#### [ ] Triton with TLX {#backend-tile-triton}
Waits until a Triton release that carries TLX is installable. The 2026-11-06 trial found no TLX in the triton 3.7.1 to 3.9.0 wheels, so cuTile goes first (owner, 2026-11-06: "we can try cutile for now since our first focus is CUDA python"). `TritonBackend` (`name = "triton"`):
- it translates tile-only kernels to Triton;
- krn's async vocabulary (`WarpSpecialized`, `PingPong`, `pipelined`, `ring`) maps to TLX async tasks, buffers and barriers where the arch has them;
- `dot` always passes an explicit input precision from krn's numeric settings;
- admission refuses thread-level code and any numeric promise Triton cannot keep, naming each.

#### [~] cuTile {#backend-tile-cutile}
The first tile backend (owner, 2026-11-06). `CuTileBackend` (`name = "cutile"`): translate tile-only kernels to cuTile Python (`cuda-tile`, Apache-2.0; it compiles through NVIDIA's tileiras wheel, Linux only). The trial measured exact results on sm_86 and sm_89, cold compiles of 100 to 400 ms and cached loads of 20 to 37 ms. Admission refuses thread-level code, naming the statement and pointing at `cuda-python`. Build this child first.

#### [~] CuTe DSL {#backend-tile-cute}
`CuteBackend` (`name = "cute"`): translate tile-only kernels to CuTe DSL, using krn's tile layouts as CuTe layouts.

### [~] Libraries {#cuda-python-libraries}
Depends: #cuda-python-backend

### [~] Examples on NVIDIA {#cuda-python-examples}
Depends: #cuda-python-backend #cuda-python-libraries #nvvm-tiles

### [~] Retire the C route {#cuda-python-retire}
Depends: #cuda-python-examples
