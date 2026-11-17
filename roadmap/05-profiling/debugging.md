## [ ] krn.debug {#debugging}
Gate: on crimson GPU 1 (RTX 3090, sm_86), pedro-cvlab (RTX 4090, sm_89) and silo (sm_120a), a kernel on the cuda-python backend shows its Python lines in compute-sanitizer and cuda-gdb, prints from the device, delivers its failures with their source sites, and hands over its IR, NVVM, PTX, cubin and SASS (owner scope, 2026-11-06).

No debug switches (owner, 2026-11-07: "I think we dont need these env vars... if there is a breakpoint() it should automatically know debug mode is on"). This overrides every `KRN_DEBUG` and `KRN_DEBUG_LINEINFO` mention below:
- line tables are always on, with no setting. A row shows the SASS instructions are otherwise identical with and without them;
- a kernel that contains `breakpoint()` is built for debugging (the trap, variable records, `-g`, no optimization), and the build's key says so;
- Python's own `PYTHONBREAKPOINT=0` still removes the breakpoints;
- a launch of a kernel with a breakpoint while no debugger is attached (the process's tracer, read from /proc/self/status, is not cuda-gdb) is refused before it is enqueued, naming the breakpoint's file and line and how to attach. So it never takes the sticky device fault;
- cute and cutile refuse a kernel with a breakpoint by name.

Order: #debug-lineinfo and #debug-artifacts come first, then #debug-source. #debug-printf and #debug-error-sites check work that is already built. Device-free checks run on the Mac, where llvmlite parses and verifies the printed NVVM text. The device rows run in the manager's hardware rounds through `tests._internals.hardware_run`.

### [~] Source stepping on the device {#debug-source}
Depends: #debug-lineinfo #debug-artifacts
Refs: 35, 37, 38

**Do.** Give `breakpoint()` a device form on the cuda-python backend. cuda-gdb stops on it at the kernel's Python line and shows the locals and the lane, and stepping moves one Python line at a time. This is the debugger task that the nvvm-printer round 14 ruling (D) waits for. Until this task lands, `breakpoint()` stays refused on cuda-python, and the error names the emulator backend. Once it lands, a kernel with `breakpoint()` is built for debugging on cuda-python with no setting (owner decision above).

**Needs.**
- #debug-lineinfo for the line tables. The locals need full debug information: libNVVM's `-g`, valid only with `-opt=0`, plus the debug option of the PTX to cubin step (the `ProgramOptions` field of the installed cuda.core; confirm its name).
- The breakpoint instruction. LLVM's NVPTX backend lowers `llvm.debugtrap` to PTX `brkpt`. The first step confirms on pedro-cvlab that libNVVM 13.5 accepts `llvm.debugtrap` and that the cubin keeps the trap, read in the SASS of #debug-artifacts. If libNVVM refuses it, the fallback is inline PTX `brkpt;`, and the owner decides on it.
- Variable records. The first step also confirms which text form of LLVM variable records libNVVM 13.5 parses. LLVM 22 prints `#dbg_declare` records where older LLVM wrote `llvm.dbg.declare` calls.
- `ir.Breakpoint`; `_internals/nvvm/statements.py` (`BREAKPOINT_OPEN`, `BREAKPOINT_INSTEAD`); `breakpoint_sites` in backends/cuda_python.py; `CUDAGdb` (`breakpoints`, `commands`, `break_on_launch`, `batch`), `Location` and `pending` in krn/debug.py.
- `examples/working/profiling/debugging/04_native_debuggers.py`, and `01_breakpoints.py` for the emulator's stops, which are the oracle.
- cuda-gdb is not a pip wheel: cuda-toolkit's extras ship no debugger. It comes with each host's CUDA toolkit. Confirm it on the three cards with `mb host list <host> --facts`.
- A trap reached with no debugger attached ends the launch with a device fault, which quarantines the stream (errors.md #error-group-progress).

**Deliver.**
- When the kernel holds a `breakpoint()`, the printer lowers `Breakpoint` to the device breakpoint at the statement's `!dbg` line. It also writes a `DILocalVariable` for each named scalar local and parameter. The backend compiles with `-g` and `-opt=0`, and the cubin cache key holds both options.
- A launch of such a kernel with no debugger attached is refused before it is enqueued, naming each breakpoint's line and how to attach. Under `PYTHONBREAKPOINT=0`, capture drops the statement, as Python does on the emulator.
- A launch that reaches the breakpoint with no debugger attached raises the device fault, never a kernel failure, and its message says that a debugger was expected.
- The krn.debug module docstring states the device form.

**Check.** On the Mac, `T tests/compiler/test_debug.py` (its breakpoint rows; manager, 2026-11-07) uses a kernel with `breakpoint()` under `if i == 3:`. Its printed module verifies under llvmlite and holds exactly one `llvm.debugtrap` call whose `!dbg` line is the `breakpoint()` line, and its build key carries `-g` and `-opt=0`; a kernel without a breakpoint carries neither. On crimson GPU 1, pedro-cvlab and silo, `T tests/cuda_python/test_breakpoint.py` runs the same kernel under `CUDAGdb(breakpoints=(Location(file, line),), commands=("print i", "continue"), batch=True)`. It stops once at that line, `print i` shows 3, and the output equals the emulator's. The same launch with no debugger attached is refused before it is enqueued, naming the breakpoint's line and how to attach (owner decision above). A genuine device fault still quarantines the stream, and the next launch raises `QuarantinedError`. Pass: both files pass, the device file on all three cards.

### [ ] Device debugger on cuda-gdb {#debug-gdb}
Depends: #debug-source

Planned (owner, 2026-11-07: "We should build our debugger on that"). cuda-gdb already stops at a krn `breakpoint()` on all three cards and prints a local by its Python name (debug round 6: pedro-cvlab job 1512, silo job 163, crimson job 2143, `print i` gives `3`).

**Do.** Make krn's device debugging one Python debugger built on cuda-gdb, with no second debugger of krn's own, and make it agentic (owner, 2026-11-07: "we should make the debugger agentic, so we can use python's new attachable debuggers"). A person or an agent attaches to a running krn process with Python 3.14's remote debugging (PEP 768: `python -m pdb -p <pid>`, `sys.remote_exec`), and krn.debug offers the same stops on the emulator and on the device. Every stop is also written as a structured record (file, line, block, lane, locals) an agent can read and answer with the next command. It drives cuda-gdb through its machine interface (`--interpreter=mi`) from `krn.debug`, the way `CUDAGdb` drives batch mode today. A stop shows the kernel's Python file, line, the block and thread (or lane) and the named locals, through the DWARF krn already prints for a kernel with `breakpoint()`. Stepping moves by Python line, and switching lanes uses cuda-gdb's focus commands. The emulator keeps `pdb` for the same kernel, and both stops print the same locals.

**Check.** On crimson GPU 1, pedro-cvlab and silo, a kernel with `breakpoint()` under `if i == 3:` stops at that line, shows `i == 3` and one other local, steps to the next Python line, switches to another lane and reads its `i`, then continues to completion. The output equals the emulator's for the same lanes. Without cuda-gdb on the host, the session is refused naming the tool and its install remedy.

### [ ] Replay {#debug-replay}
Refs: 120

Reproduce a captured failure under the recorded target and numerical envelope while reporting instrumentation-induced execution changes.

### [ ] Unsupported inspection {#debug-refusal}
Refs: 35, 37, 38

Return actionable capability errors when stepping, capture or counters are unavailable instead of silently presenting synthetic data.

### [ ] Diagnostic rules {#debug-rule-records}
Refs: 35, 37, 38

Represent register caps, spills, cache reuse, false sharing, index width, bank conflicts and subgroup-width diagnostics with required facts, severity, unknown states and one reproducer each.

### [~] NVVM line info {#debug-lineinfo}
Depends: #cuda-python-backend

**Do.** Carry the kernel's Python lines into the cubin on the cuda-python backend. Line tables are always on (owner decision above): the NVVM printer attaches a `!dbg` location to each instruction, taken from the span of the IR statement it lowers. libNVVM compiles with `-generate-line-info`, and the PTX carries `.file` and `.loc` directives that name the Python file. compute-sanitizer and cuda-gdb then report Python lines. `compiler/artifacts.py` stops refusing `lineinfo` for cuda-python.

**Needs.**
- `Node.span` in `compiler/ir.py`, which holds the file, line and column of every statement; `Lowered.lines` and `Lowered.options` in `backends/lowered.py`.
- The printer (`_internals/nvvm/module.py`, `function.py`, `statements.py`), `libnvvm_flags` (`_internals/nvvm/flags.py`), and `CoreCompiler._ptx` and `cubin` (`_internals/cuda/core_compiler.py`). These pass flags to libNVVM directly, because `ProgramOptions` cannot spell them.
- libNVVM's `-generate-line-info` (line tables) and `-g` (full debug information, valid only with `-opt=0`). The libNVVM API reference names both up to CUDA 12.0.1 (docs.nvidia.com/cuda/archive/12.0.1/libnvvm-api/group__compilation.html). The first step confirms both on libNVVM 13.5 on pedro-cvlab and records any refusal verbatim. The PTX to cubin step must keep the lines too: confirm the line-info field of `ProgramOptions` in the installed cuda.core.
- The metadata libNVVM requires, from the "Source Level Debugging Support" section of the NVVM IR specification: `!llvm.dbg.cu`, the `Debug Info Version` module flag, `DICompileUnit`, `DIFile`, `DISubprogram` and `DILocation`. Confirm there which `emissionKind` gives line tables alone, and which language tag libNVVM and cuda-gdb accept.
- Line tables only. Variable records wait for #debug-source.
- `ComputeSanitizer` and `Sanitizer` in krn/debug.py; `examples/working/profiling/artifacts/03_line_info_artifacts.py`.
- compute-sanitizer is not in the krn env. The `nvidia-cuda-sanitizer-api` wheel (cuda-toolkit's `sanitizer` extra) may ship its executable. Confirm that, or use the host's CUDA toolkit, and record which with `mb host list <host> --facts`.

**Deliver.**
- The printed module has one `DISubprogram` per kernel, with the kernel's name, its Python file and its `def` line. Every instruction in the kernel body carries a `!dbg` `DILocation`. An instruction the compiler adds, such as a check or a record write, takes the span of the statement it serves.
- `CoreCompiler` passes `-generate-line-info` to libNVVM and asks the PTX to cubin step for line info.
- The SASS instructions with and without line tables are identical apart from the line information (a row compares them on the card, and the PTX on the Mac).
- The line-info option joins `Lowered.options`, so the cubin cache keeps the two builds apart.

**Check.** On the Mac, `T tests/nvvm/test_lineinfo.py` prints `saxpy` (tests/kernels/admission.py) and `reciprocal_checked` (tests/kernels/errors.py) with line info. Both modules parse and verify under llvmlite, every instruction in a kernel body carries `!dbg`, and every `DILocation` line is a line of the kernel's file. The record writes of `reciprocal_checked` take the line of their `raise`. Without line info, the text equals the text printed before this task. On crimson GPU 1, pedro-cvlab and silo, `T tests/cuda_python/test_lineinfo.py` checks the PTX of `saxpy`: it has a `.file` directive naming its Python file and `.loc` lines inside the kernel's lines. A kernel whose store index runs one past its tensor (the emulator raises `IndexError`, and the device does not check) runs under `ComputeSanitizer(tool=Sanitizer.MEMCHECK)`. compute-sanitizer reports an invalid global write at the Python file and line of the store. Pass: both files pass, the device file on all three cards.

### [~] Inspectable lowering {#debug-artifacts}
Depends: #cuda-python-backend

**Do.** Hand over every stage of the cuda-python route through `krn.debug.inspect_kernel` and `KRN_DEBUG_KEEP`: the typed IR text, the NVVM IR text, the PTX, the cubin and its SASS. Each artifact comes from the compile the launch uses, through the toolchain the stack ships.

**Needs.**
- In krn/debug.py: `Artifact` (`IR`, `SOURCE`, `PTX`, `CUBIN`, `SASS`, `ASM`), `Inspection` and its `save`, `Debug.keep`, `KRN_DEBUG_KEEP`, `KRN_DEBUG_DUMP_DIR`, `inspect_kernel` and `emit`. In `compiler/artifacts.py`: `emit`, `format_ir` and `inspect_kernel`, which build only `IR` and `SOURCE` today.
- `CoreCompiler._ptx` and `cubin` (`_internals/cuda/core_compiler.py`), the cubin cache (`_internals/cuda/cubins.py`) and `Lowered.text`.
- A disassembler. The krn env resolves `nvidia-nvvm`, `nvidia-nvjitlink`, `cuda-core`, `cuda-bindings` and `nvidia-cuda-cupti`, but neither `nvidia-cuda-nvdisasm` nor `nvidia-cuda-cuobjdump`. Both are PyPI wheels (cuda-toolkit's `nvdisasm` and `cuobjdump` extras). The first step installs `nvidia-cuda-nvdisasm` in the krn env on pedro-cvlab and finds the executable inside the wheel. It confirms that nvdisasm reads a cubin that cuda.core linked, and that its line-info option (`--print-line-info` in its documentation) shows the Python lines. Then the wheel joins the `nvidia` extra or a new extra (owner decision).
- The disassembler runs as a subprocess on a temporary cubin file. It is a vendor tool, not a compile step.
- `examples/working/profiling/artifacts/03_line_info_artifacts.py` and `examples/working/primitives/lowering/04_inspectable_lowering.py`, which read these artifacts.

**Deliver.**
- On cuda-python, `Artifact.SOURCE` is the NVVM IR text the printer wrote, and `Inspection.save` writes it as `<kernel>.ll`. `Artifact.PTX` is libNVVM's PTX, `Artifact.CUBIN` the linked cubin and `Artifact.SASS` its disassembly. All of them come from the build the launch uses, never from a second compile with other options.
- The docstring of `Artifact.SOURCE` reads "the text the backend compiles: NVVM IR on cuda-python". `krn.debug.emit` and `krn.debug.inspect_kernel` take the signatures of `compiler/artifacts.emit` and `compiler/artifacts.inspect_kernel`, so nothing of the retired route stays in their parameters or return types.
- `KRN_DEBUG_KEEP=all` keeps every artifact the serving backend makes, for every launch and not only for `inspect_kernel`; the files go to `KRN_DEBUG_DUMP_DIR` (manager, 2026-11-07). `ASM` is not an artifact until the llvmlite CPU backend makes one, so an `asm` in `KRN_DEBUG_KEEP` is refused with the `SettingError` that lists the artifacts, `sass` among them (manager, 2026-11-07: dead members removed).
- With line info (#debug-lineinfo), the PTX keeps its `.loc` lines and the SASS listing shows the Python lines.
- A missing disassembler refuses `SASS` by name, with the install remedy (#debug-refusal). The other artifacts still build.

**Check.** On the Mac, `T tests/compiler/test_debug.py` inspects `saxpy` for an sm_89 target. `inspect_kernel` with `artifacts={IR, SOURCE}` gives IR text with a `(line N)` mark on every statement, and NVVM text that parses and verifies under llvmlite. `KRN_DEBUG_KEEP=asm` raises the `SettingError` that lists the artifacts, `sass` among them. On crimson GPU 1, pedro-cvlab and silo, `T tests/cuda_python/test_artifacts.py` sets `KRN_DEBUG_KEEP=all`. It saves `saxpy-<digest8>.ir`, `.ll`, `.ptx`, `.cubin` and `.sass`. The PTX `.target` names the card's architecture. The cubin has the sha256 of the cache entry the launch loaded. The SASS names `saxpy` and a line of its Python file. Pass: both files pass, the device file on all three cards.

### [~] Device print {#debug-printf}
Depends: #cuda-python-backend

**Do.** Check in-kernel `print` on the cuda-python backend on the three cards, as the nvvm-printer round 18 ruling (3) settled. `print` lowers to `vprintf(format, buffer)` with a packed argument buffer. The output appears at the next synchronize, and the order of lines across threads is unspecified. The lowering is built (`_internals/nvvm/printing.py`); this task adds the device rows and states the limits.

**Needs.**
- `Printing.prepare` and `Printing.call`: `%lld`, `%llu`, `%g`, and `True` or `False` through `%s`.
- The device-free rows of `tests/nvvm/test_printing.py`. The emulator's printed text is the oracle.
- `examples/working/primitives/diagnostics/04_print_assert_bounds.ipynb`.
- The device writes into a fixed FIFO (`CU_LIMIT_PRINTF_FIFO_SIZE`, about 1 MiB by default), which the driver flushes at a synchronize. Lines past a full FIFO are lost without a count.
- The lines reach file descriptor 1 of the process, not `sys.stdout`, so a test reads them with pytest's `capfd`.

**Deliver.**
- `tests/cuda_python/test_print.py`, with device rows only.
- The krn.debug module docstring (layer 1) states the three rules and the FIFO bound. krn cannot count lost lines, so it never claims a complete transcript.

**Check.** On the Mac, `T tests/nvvm/test_printing.py` keeps passing. On crimson GPU 1, pedro-cvlab and silo, `T tests/cuda_python/test_print.py` runs a kernel over 64 threads. Each thread prints an i32, an f32, a u64 and a bool, with a `%` in the literal text. By the time `stream.sync()` returns, 64 lines are written, and their multiset equals the emulator's 64 lines. Pass: the device file passes on all three cards.

### [~] Error sites on the cards {#debug-error-sites .verify}
Depends: #cuda-python-backend #nvvm-errors #error-debug

**Do.** Check, without new source code, that the error records already built deliver their source sites on the cuda-python backend. Each delivered exception carries the notes `raised in kernel K at FILE:LINE:COL` and `item I (block B, thread T)`, and `krn.debug.locate` reads the same site back. The record layout, the IR raise, the emulator path and the notes are done (errors.md #error-records-layout, #error-records-ir, #error-records-emulator, #error-classes). The NVVM writer is #nvvm-errors.

**Needs.**
- `krn.debug.locate` and `Failure`.
- `reciprocal_checked` in `tests/kernels/errors.py`; `every_third` in `tests/helpers/error_kernels.py`.
- The `cuda` rows of `tests/exceptions/test_device_locate.py` and `test_device_groups.py`.
- `examples/working/primitives/capstones/05_actionable_failures.py`, which expects `item N (...)`.
- Only emulator and cuda-python rows count as evidence. The errors.md checks written for the retired routes do not.

**Deliver.** No source change. A `cuda` row that lacks the note assertions of #error-debug gains them. A failure is fixed in the task that owns the code (#nvvm-errors or #error-debug), not here.

**Check.** On the Mac, `T tests/exceptions/test_host.py -k notes` passes on the emulator. On crimson GPU 1, pedro-cvlab and silo, `T tests/exceptions/test_device_locate.py tests/exceptions/test_device_groups.py -k cuda` runs through the cuda-python backend. `reciprocal_checked` with `x = [1, 0, 2]` raises a bare `ValueError("zero at 1")`. Its first note matches `raised in kernel reciprocal_checked at .*errors.py:\d+:\d+`, and its second matches `item 1 \(block \d+, thread \d+\)`. `locate` returns the same kernel, line and item. `every_third()` on `Blocks(2, threads=8)` gives `total_observed == 5` and the emulator's notes for each member. Pass: the notes are identical on the emulator and on all three cards.
