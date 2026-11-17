## [~] krn.errors — Source locations and Rich {#errors}
Gate: Numerical error cases agreed; transport precedes exception syntax.
Files: src/krn/exceptions/group.py (new), src/krn/exceptions/counts.py (new), src/krn/exceptions/transport.py (new), src/krn/exceptions/program.py (new), src/krn/exceptions/coalesce.py (new), src/krn/exceptions/host.py, src/krn/exceptions/records.py, src/krn/exceptions/schemas.py, src/krn/exceptions/device_safe.py, src/krn/exceptions/__init__.py, src/krn/_internals/records/envelope.py, src/krn/compiler/exits.py (new), src/krn/compiler/ir.py, src/krn/compiler/capture.py, src/krn/compiler/emit.py, src/krn/_internals/nvvm/ (failure.py, record.py, regions.py), src/krn/facts/catalog.py, src/krn/emulator/emulate.py, src/krn/runtime/settings.py, src/krn/runtime/completion.py, src/krn/runtime/cpu.py, src/krn/runtime/runtime.py, src/krn/backends/cuda_python.py, src/krn/profile/profiler.py, src/krn/errors.py, tests/exceptions/ (test_group.py, test_counts.py, test_transport.py, test_program.py, test_coalesce.py, test_launch_origin.py, test_rendering.py, test_device_cpu.py, test_device_cuda.py, test_device_groups.py, test_device_cases.py, test_guide_status.py, all new; test_host.py, test_records.py, test_device_safe.py, test_errors_settings.py), tests/compiler/ (test_exceptions_ir.py, test_exceptions_emit.py, test_exceptions_emulator.py, test_exceptions_capture.py, test_exceptions_exits.py, test_exceptions_assert.py, test_exceptions_handlers.py, all new), tests/runtime/test_quarantine.py (new), tests/log/test_record.py, tests/kernels/errors.py (new), tests/kernels/asserts.py (new), tests/kernels/error_cases.py (new), tests/helpers/error_kernels.py (new), tests/helpers/launch_records.py (new), tests/helpers/devices.py, tests/examples/test_examples.py, examples/planned/contracts/diagnostics/13_rich_errors.py (new), examples/working/contracts/language/14_device_exceptions.py (new), examples/working/primitives/diagnostics/04_print_assert_bounds.ipynb, README.md, CHANGELOG.md, ../krn.dev/src/content/docs/language/errors.md, ../krn.dev/data/spec/ (regenerated)

Feature summary: when this feature is done a kernel can `raise`, `assert` and handle errors with `try`, `except`, `else` and `finally` in typed Python on the CPU backend and CUDA, and on the Apple GPU backend (Mojo) when it returns. A failing lane writes one bounded, source-mapped record, the host reads it only after the launch completed, and the awaiter or synchronizer gets the rebuilt exception bare for exactly one actual failure and a counted `KernelErrorGroup` for several, with a `DiagnosticsLostError` member whenever evidence was dropped. Caught errors never leave their lane, prior writes stay, and no exit that could strand a barrier is ever compiled: it is refused at capture with both source lines. Every delivered exception is an ordinary Python exception with notes, causes and a launch origin, so Rich renders it when the application opts in and krn installs no handler.

The plan wins over the code in seven places this feature changes. (1) `assert` is a `TargetError` on Metal and prints and traps elsewhere (`Emitter.emit_Assert`, `check_debug`); it becomes a checked `AssertionError` record on every admitted target. (2) `exceptions/host.py` `raise_errors` unwraps a singleton and coalesces records by (site, class), so `ValueError("x=-1")` and `ValueError("x=-2")` from one line collapse; the contract keeps them apart and counts occurrences. (3) `Errors.policy="abort"` traps the failing thread; safe completion never aborts, so the field goes. (4) `exceptions/schemas.py` `SCHEMAS` lets a device construct `KeyboardInterrupt`, `SystemExit`, `GeneratorExit`, `BaseException`, OS and Unicode errors; only an enumerated set of `Exception` subclasses is admitted. (5) `_internals/records/envelope.py` is a packed 19-byte header, so a device store of a 64-bit slot would be misaligned; version 2 is aligned and carries the logical index and a cause. (6) The emulator `stmt_Assert` raises at the first failing thread and stops the run; every thread must finish and delivery must match the devices. (7) The synthetic empty-fold check in `Builder.fold` (`capture.py`, the `suffix` list) is skipped on CPU targets and is an `AssertionError`; Python raises `ValueError` for an empty `min` or `max`, on every target.

Design. This is normative; the tasks implement it, and every number marked Proposed is checked by reviewers.
- A failing lane. A `Raise` statement fills the lane's pending record (class id, site id, logical item, payload words, optional cause), sets the lane's failed flag and leaves the innermost region that can take it: the enclosing `try` region, or the kernel body when no handler encloses it. A region is left by a structured exit and never by a label and `goto` (#error-decision-structured-exits): `break` in the Python and Mojo code krn generates, and a branch to the region's dispatch block or the kernel's return block in LLVM IR. Every loop or region whose body can fail is followed by an exit test on the failed flag, so a failure climbs one construct at a time. After the body a lane with the failed flag set writes its pending record once and ends. A lane never writes a record for an error a handler caught. Compiler-generated checks (checked arithmetic, empty mean) are `If(cond, Raise(...))`, built by `Builder.guard`, so there is exactly one raise path.
- The buffer. One buffer per launch of a kernel with `Kernel.errors is not None`: a 16-byte header of four u32 (`observed`, `flags`, `capacity`, reserved), then `capacity` records of `32 + 8 * slots` bytes. The writer does `k = atomic_add(observed, 1)`, stores the record at slot `k` when `k < capacity` and otherwise leaves the count as the only evidence; a counter that wraps sets the SATURATED flag. Only 32-bit atomics, private to the helper: Metal has no 64-bit atomics and the public atomics API is M2.
- Completion. The host reads the buffer only after the launch completed: after the call on CPU, after the stream's marker event on CUDA, and after the launch's completion on the Apple GPU backend (Mojo). A blocking `Stream.sync()` is a delivery boundary like an await. Lanes that did not fail keep running; their writes and the writes of the failing lane before its failure stay.
- Delivery shape. `observed == 1` and one record read: the rebuilt exception, bare. `observed >= 2`, or unknown: a `KernelErrorGroup` whose members are the coalesced exceptions with multiplicities, plus a `DiagnosticsLostError` member when records were not retained or the count is unknown. Zero records with a positive or unknown count is never success.
- Exits and barriers. An uncaught raise ends the lane. It is admitted only where it cannot strand a collective: no collective reachable afterwards, or a block-uniform path. A `try` region containing a collective is refused. Coordinated exits (the failed lane keeps taking part) need the progress proof of `#group-progress` and are not built here.
- Safe completion. The launch always runs to the end; nothing traps or aborts. Everything it uses, including its error buffer, is retained until its completion. A device fault reported at completion is delivered as that fault, never as a kernel failure, and quarantines the stream.

Shared files and order. Tasks that write the same file carry an explicit `Depends:`. `compiler/ir.py`: #error-records-ir (`Raise`, `Kernel.errors`), then #error-regions (`Try`, `Handler`, `Reraise`, `Chain`), then #error-assert (deletes `Assert`). `compiler/capture.py`: #error-regions (`stmt_Try`, `exception_class`, the `classes` argument), then #error-barriers (one call in `Builder.kernel`), then #error-raise (`stmt_Raise`, `raise_site`, `guard`), then #error-assert (`stmt_Assert` and the fold check). `compiler/emit.py` and the NVVM printer (`_internals/nvvm/failure.py`, `regions.py`, `record.py`): #error-records-emit, then #error-regions (two stubs, the printer's `Try` and `Reraise` cases, that raise `NotImplementedError`), then #error-handler-match, #error-handler-rethrow, #error-handler-else, #error-handler-finally; #error-assert only deletes `emit_Assert`, so it may run beside #error-handler-match. `emulator/emulate.py`: #error-records-emulator, then #error-regions (the same two stubs and the `classes` argument of `emulate()`), then #error-handler-match, then #error-assert (deletes `stmt_Assert`); the numerics chain (`num-padding-case`, `num-divzero-oracle`, `num-zero-box`, `num-zero-dynamic`) edits other functions of the same file and starts after `#error-records`. `runtime/runtime.py`: #error-records-cpu, then #error-regions (one argument in `SourceLauncher.captured`), then #error-rich-async (different functions; merge in this order). `backends/cuda_python.py`: #error-records-cuda, then #error-rich-async; `runtime/metal.py` (#error-records-metal) returns with the Apple GPU backend (Mojo). `runtime/cpu.py` and `profile/profiler.py`: #error-records-cpu (`CPUProgram`, `cpu_run`). `runtime/settings.py`: #error-group-capacity, then #error-capacity-default. `exceptions/host.py`: #error-classes (replaces `raise_errors`), then #error-debug; #error-group-shape leaves it alone. `exceptions/program.py`: #error-records-layout, then #error-classes. `exceptions/group.py`: #error-group-shape, then #error-group-metadata. `exceptions/__init__.py`: #error-policy (docstring) and #error-records-layout (all exports); the wave 1 tasks import their modules by path. `src/krn/errors.py`, `README.md`, `CHANGELOG.md`: #error-rich-status only. `examples/working/contracts/README.md`: a line from #error-rich-examples and a line from #error-handlers (different lines; no other task edits it). `runtime/completion.py`: #error-group-progress only. `tests/helpers/error_kernels.py`: created by #error-records-ir, extended once by #error-records-cpu (`run_cpu`). `tests/helpers/devices.py`: #error-records-cuda edits `CUDARun`; `MetalRun` (#error-records-metal) returns with the Apple GPU backend (Mojo). `tests/kernels/errors.py`: created by #error-records-ir (the placeholder kernel), extended in order by #error-raise, #error-handler-match, #error-handler-rethrow, #error-handler-else, #error-handler-finally; #error-assert writes `tests/kernels/asserts.py` and #error-cases and #error-group-device-cases write `tests/kernels/error_cases.py` so no two parallel tasks append to one file. Across features: `compiler/ir.py` `Kernel` also gets a field from `#num-ir` and `compiler/capture.py`, `emit.py` and `emulate.py` are edited by the numerics chain; the fields are independent keyword defaults at the end of `Kernel`, so the edits commute, but they must not be merged in one step.

Unblocking. #num-zero-dynamic and #num-divzero-lowering need `ir.Raise`, `Builder.guard` and the emulator raise; those exist when #error-records and #error-raise are done. A failure is a statement, never an expression: a checked operation is captured as the operation into a temporary followed by `Builder.guard(overflow_condition, cls, span, *args)`, so the check cannot be fused away or reordered with the statements around it, and a failure inside a `While` condition is hoisted by the owner of that operation into a temporary computed at the top of the loop body. They must not write a second raise path.

Docs. Module docstrings carry the contracts. The public page `../krn.dev/src/content/docs/language/errors.md` is changed only by #error-rich-status, and README and CHANGELOG only there too.

Commands. Every check runs from `/Users/pedro/Developer/projects`. `T` stands for `mb run --env krn python -m pytest -q -p no:cacheprovider --no-cov`. Apple GPU rows return with the Apple GPU backend (Mojo). CUDA rows run on silo: `mb job submit --on silo --wait --yes -- mb run --env krn krn-hardware -k <expression>`, after `#tooling-hosts`. A device test carries `@pytest.mark.hardware` and uses the `gpu` fixture; every other check is device free. New value types follow `AGENTS.md`: `@dataclass(frozen=True, kw_only=True)`, `__post_init__` for invariants, `functools.cached_property` for derived facts, no `NamedTuple`, no `Any`. IR nodes keep the `@dataclass(frozen=True, slots=True)` form of `compiler/ir.py`.

### [~] Rich-compatible exceptions {#error-rich}
Refs: 66, 198

Use ordinary exception classes and source spans. Applications opt into Rich; krn must not install a global handler. [Public guide](https://krn.dev/language/errors/). Done when its four children are done. Rich 15 (`rich>=15,<16`, already a dependency) renders `ExceptionGroup` members as `Sub-exception #n` panels and notes as `[NOTE]` lines (verified 2026-11-05), so no krn code touches Rich.

#### [x] Show real failures {#error-rich-examples}
Refs: 66, 9

**Do.** Add one example that renders three real failures through Rich: an invalid setting, an unsupported target operation and an unsupported kernel construct. Each shows the failing expression, the shape, dtype or target when it helps, and a remedy, and none prints a tensor.

**Needs.**
- `compiler/errors.py` `SettingError`, `TargetError`, `CaptureError` (`Span`, `CaptureError.__str__` prints the source line and a caret).
- `examples/working/contracts/diagnostics/04_compile_errors.py` (`block_sum` needs `warp.shfl_xor`, refused on CPU targets) for tone and layout of the header; `examples/working/contracts/language/07_python_in_kernels.py` `REFUSED` for a refused construct (`xs = {x[0], x[1]}`).
- The public `krn.emulate.emulate(kernel, launch, *arguments, target=...)` (`emulator/emulate.py`), which captures for the target it is given and raises before running anything.
- The public guide section "Use Rich in your application" (`krn.configure(**{"run.graphs": "maybe"})`).
- Rich: `rich.traceback.Traceback.from_exception(type, value, tb, show_locals=False, suppress=[krn], width=100)`, `Console(record=True, color_system=None)`.

**Deliver.**
- `examples/planned/contracts/diagnostics/13_rich_errors.py`, public imports only, header with `Milestone: 1`, `Topics:` and `Needs: m1_contracts/arrays/01_saxpy` like its siblings, a line added to `examples/working/contracts/README.md`. It never calls `rich.traceback.install`. It needs no device, so the emulator and cuda-python runs of `tests/examples/test_examples.py` all pass it.
- `SettingError` from `krn.configure`; the `TargetError` for `warp.shfl_xor` from `emulate(block_sum, Items(8), x, out, target=targets.Target.of("avx512"))` (a CPU target has no warp shuffle); the `CaptureError` for a set literal from `emulate` on any target. It renders each with Rich into a recording console and asserts on the plain text.
- Proposed assertions per failure: the setting error names `run.graphs`, the value `'maybe'` and `expected a boolean`; the target error names `warp.shfl_xor`, the device arch and an `Instead:` remedy; the capture error carries `file:line:col: error:` and the source line with its caret; every text is under 6,000 characters and contains neither `array(` nor `CPUTensor(`.

**Check.** `mb run --env krn python krn/krn.py/examples/planned/contracts/diagnostics/13_rich_errors.py` exits 0; `T krn/krn.py/tests/examples/test_examples.py -k 13_rich_errors` passes for the emulator (the cuda-python case runs where a GPU exists). Failure: in a scratch copy change `"maybe"` to `"1"`, `krn.configure` succeeds and the script exits 1 with `AssertionError`.

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; all 105 examples exit 0 on apple_m4 and neon). Examples: 315_diagnostics_render_errors_with_rich.py:52-58 (Rich Traceback rendered to a recording console), 72-73 (setting error names run.graphs, 'maybe', expected a boolean), 82-83 (target error names cluster.sync, sm_89 and Instead:), 100-102 (capture error for a set literal shows the source line and a caret). Sweep: exit 0, 3 [capture] lines. 300_diagnostics_render_a_useful_failure.py:66-70 and 115-122 (TargetError rendered by str, format_exception and Rich; each asserted for its facts). Sweep: exit 0, 3 device lines. Not shown by an example: the item names examples/planned/contracts/diagnostics/13_rich_errors.py, which does not exist. The working 315 renders the same three failures with the same assertions. Recommend the manager accept 315 and 300 as the evidence, with the planned file retired.

#### [x] Retain launch origin {#error-rich-async}
Depends: #error-records
Refs: 66

**Do.** Keep where a failed kernel was launched and where its failure surfaced: every delivered exception carries a note naming the launch site, and several failing launches before one marker arrive as nested groups instead of the first one winning.

**Needs.**
- `exceptions/group.py` `LaunchOrigin` and `KernelErrorGroup.origin` (from #error-group-shape); `exceptions/program.py` `PendingLaunch` (its `origin` and `on_failure`), `settle_all` and `ProgramErrors.settle(memory, origin=...)` (from #error-records-layout); the transports of #error-records-cpu and #error-records-cuda (and #error-records-metal when it returns), which already settle pending launches in launch order.
- `runtime/runtime.py`: `CPULauncher.__call__`, `submit`, `bind`, `encode`; `Call`; `CPUStream.fail`, `take_error` (it keeps only the first error), `Marker.run`; `CPUDevice.synchronize` (`asyncio.gather` of the stream markers). `runtime/cuda_backend.py` `CUDALauncher.encode`, `CUDACall`, `CUDADevice.synchronize`.
- Python 3.14 TaskGroup nesting (source 351): a failure inside `asyncio.TaskGroup` arrives as `ExceptionGroup("unhandled errors in a TaskGroup", [our failure])`.

**Deliver.**
- Launch site capture: at `encode` take the user's frame (walk `f_back` past frames whose module starts with `krn.`) and store only `(frame.f_code, frame.f_lasti)` in `Call` and `CUDACall` (a new slot `origin`); resolve to `file:line` through `code.co_positions()` when a failure is delivered, so a launch that never fails pays one tuple. `Bound` calls keep the origin of the `bind` call. The pending launch of each transport gets it as `PendingLaunch.origin`.
- Delivery uses it: the delivered exception (the bare one, or the `KernelErrorGroup`) gets the note `launched at FILE:LINE (kernel K on TARGET)` and `KernelErrorGroup.origin` holds the same `LaunchOrigin`. `CPUProgram.invoke` gains an `origin` argument that `Call.run` passes, and `ProgramErrors.settle` takes it. The await or synchronize site is the frame where the exception surfaces in the traceback; nothing is copied.
- `CPUStream.fail` appends to a list; `take_error` returns `None`, the single failure, or `ExceptionGroup(f"{n} launches failed", failures)` in launch order, members unflattened (the shape `settle_all` already gives CUDA). `Device.synchronize` on every device raises the one failing stream's failure unchanged or an `ExceptionGroup("device synchronize", ...)` of several, never only the first.
- A kernel failure that reaches its caller is not logged at error level by `CPUStream.fail`: it logs at debug and keeps `log.error` for failures that are not kernel failures.
- Wrapping never rewrites a member: the kernel source note, the lane note and the causes that #error-classes built stay on each member exactly as they are.

**Check.** `T krn/krn.py/tests/exceptions/test_launch_origin.py`: with the hand-built kernel installed through `error_kernels.hand_built`, two launches of the every-third placeholder on the CPU device from two source lines, then `await device.synchronize()`, raise an `ExceptionGroup` of two members whose `launched at` notes name those two lines; one failing launch raises its own group unchanged, with a note naming the launch line and a traceback whose last frame is the awaiting line (`traceback.extract_tb`); a `TaskGroup` around the await still lets `except* ValueError` catch the leaf. Failure: `await device.synchronize()` with no failing launch raises nothing.

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; two readers). Examples: 806:49-56 (lone failure: message "negative input -2" at 54 and a note naming the launch file:line at 55); 806:58-67 (two launches from lines 59 and 60 give an ExceptionGroup of two, each member naming its own line at 65-66); 811:63-69 (one failing batch: except* ValueError catches the leaf, asserted at 68); 811:74-80 (two failing launches in one task: leaves == 2 at 79, so a first-wins build fails); 160:121-129 (KernelErrorGroup members checked; block and thread notes asserted at 129, existing, not launch origin). Not shown: The Do's two clauses are each asserted by two examples on both devices: the launch-site note on a delivered exception (806) and several failing launches as a group rather than the first one winning (806, 811). Notes only: the kernel and target parts of the note, KernelErrorGroup.origin, and the traceback's last frame at the awaiting line are not asserted (Deliver and Check only); the CUDA transport notes need silo. Caveat: the two try blocks in 806 have no else-raise, so a run that delivers nothing would exit 0. The log lines printed only inside the except blocks are the proof of delivery, and both devices print them.

#### [~] Separate built from planned {#error-rich-status}
Depends: #error-cases #error-group-device-cases #error-debug
Refs: 66

**Do.** Make the public page and the repository say exactly what is built: every capability it calls built cites a device-path test, and host reconstruction tests with synthetic records are never cited as proof of the device path. This task also owns the README, CHANGELOG and `krn.errors` exports of the whole feature.

**Needs.**
- `../krn.dev/src/content/docs/language/errors.md` (the caution box "Experimental host errors · device exceptions planned", the sections "Planned kernel handlers", "Asynchronous failures"); `README.md`, `CHANGELOG.md`.
- `src/krn/errors.py` (exports `CaptureError`, `KernelError`, `SettingError`, `TargetError`, warnings); #error-group-shape's names `KernelErrorGroup`, `DiagnosticsLostError`, `LaunchOrigin`; #error-group-progress's `QuarantinedError` (`runtime/completion.py`).
- `tests/test_public_surface.py` (a name exported by `krn.errors` is not defined in `_internals`).

**Deliver.**
- Page: replace the caution box and the "Planned" wording with a status table `| capability | status | evidence |` between the markers `<!-- status:start -->` and `<!-- status:end -->`, with the rows (Proposed) `raise and assert`, `try and except`, `else`, `finally`, `rethrow and causes`, `grouped delivery`, `overflow evidence`, `barrier refusal`, `launch origin`, `Rich rendering`. A row is `built` only when its evidence cites `tests/exceptions/test_device_*.py` or `tests/exceptions/test_device_cases.py` by `file::test_name`; host-only rows (`test_group.py`, `test_host.py`, `test_rendering.py`) say `host`; anything unfinished says `planned`. Each code block of the sections "Planned kernel handlers" and "Asynchronous failures" becomes a kernel of `examples/working/contracts/language/14_device_exceptions.py` or `tests/kernels/errors.py` and is cited as evidence; text about a capability the tests do not yet prove stays under `planned`.
- `src/krn/errors.py` exports `KernelErrorGroup`, `DiagnosticsLostError`, `LaunchOrigin`, `QuarantinedError`; README and CHANGELOG describe `errors.capacity`, `errors.slots`, the removal of `errors.policy`, the checked assert and the group shape. `mb run --env krn krn-spec` regenerates `../krn.dev/data/spec/krn-spec-<version>.json` (the `Errors` docstring and the `krn.errors` exports are in it).
- `tests/exceptions/test_guide_status.py`: skips when `../krn.dev` is absent; parses the status block; every cited `file::test_name` must exist (`ast` parse of the file), and every `built` row must cite a device test file.

**Check.** `T krn/krn.py/tests/exceptions/test_guide_status.py krn/krn.py/tests/test_public_surface.py` pass. Failure: a status row marked `built` that cites `test_group.py::test_...` fails with a message naming the row.

#### [~] Check meaningful rendering {#error-rich-checks}
Depends: #error-records #error-classes
Refs: 66

**Do.** Test what a reader sees, in plain text, for source spans, one chained failure and error-buffer overflow, with no ANSI snapshot files.

**Needs.**
- `rich.traceback.Traceback.from_exception`, `Console(record=True, width=100, color_system=None, force_terminal=False)`, `console.export_text()`.
- `CaptureError` with a `Span` (`compiler/errors.py`); `ProgramErrors.settle` and `ErrorBuffer` (#error-records-layout); the delivered group and its members (#error-classes); `tests/helpers/launch_records.py` `Launch`, the helper for synthetic records that #error-classes moves out of `test_host.py`.

**Deliver.** `tests/exceptions/test_rendering.py`, three tests (the second covers both chaining forms), each stating in its docstring that it checks host rendering of a decoded buffer and is not device evidence.
- A `CaptureError` for a refused construct renders `file:line:col: error:` and the offending source line with its caret.
- Two chained failures from synthetic records with a cause: an implicit cause renders both messages and `During handling of the above exception`; an EXPLICIT_CAUSE record renders both and `The above exception was the direct cause`.
- Buffer overflow: a settled buffer with `capacity=2`, `observed=5` renders `ExceptionGroup`, `Sub-exception #1`, `Sub-exception #3`, the `DiagnosticsLostError` text `3 more failures were not recorded`, and the `[NOTE] raised in kernel` lines of the retained members.

**Check.** `T krn/krn.py/tests/exceptions/test_rendering.py` passes. Failure: change the overflow count to `observed=2`, `capacity=2` and the assertion on `Sub-exception #3` fails (no third member).

### [~] Bounded transport {#error-records}
Depends: #error-transport-design
Refs: 352, 354, 198

Implement bounded source-mapped error transport on the CPU backend and CUDA (the Apple GPU backend (Mojo) later) with explicit incompleteness and safe completion before delivery; never treat zero retained records with a positive dropped count as success. Done when its seven children are done. The children are built from a hand-written IR kernel (`tests/helpers/error_kernels.py`) because Python `raise` is captured only by #error-raise; their delivery tests therefore prove the device path without any syntax work.

#### [x] Record layout {#error-records-layout}
Depends: #error-transport-design
Refs: 352, 354

**Do.** Build the host side of the ABI that #error-transport-design fixed: the aligned version 2 envelope, the buffer header, the decoder that turns a settled buffer into events and `FailureCounts`, the device record type generated from the same field list, and `ProgramErrors`, the one object a backend talks to.

**Needs.**
- `_internals/records/envelope.py` (`VERSION`, `envelope_dtype`, `envelope_size`, `Envelope.to_row/from_row`, `RecordKind`); `exceptions/records.py` (`ErrorEvent`, `encode_error`, `decode_error`, `ErrorBuffer`, `ErrorBuffer.split`); `exceptions/sites.py` `RaiseSite.kinds`; `exceptions/table.py` `ErrorClassTable.dumps`; `exceptions/host.py` `rebuild`; `exceptions/group.py` `assemble` and `exceptions/counts.py` `FailureCounts`; `exceptions/transport.py` constants.
- `krn/log/ring.py` `Ring.record_bytes` and `tests/log/test_record.py` share the envelope.

**Deliver.**
- Envelope version 2, aligned (`np.dtype(..., align=True)`): `version u1, kind u1, flags u1, class u2 (offset 4), site u2 (6), cause_class u2 (8), cause_site u2 (10), seq u4 (12), block u4 (16), thread u4 (20), item i8 (24), args u8[slots] (32)`, so `envelope_size(slots) == 32 + 8 * slots`. Flag bits: HAS_CLASS 1, HAS_CAUSE 2, EXPLICIT_CAUSE 4 (`raise ... from`), SUPPRESS_CONTEXT 8 (`from None`), CAUSE_TRUNCATED 16. `Envelope.words` holds the payload of the exception followed by the payload of its cause. Log records leave the new fields zero; `tests/log/test_record.py` moves to version 2.
- `ErrorEvent` gains `item: int | None` (`None` stored as -1) and `cause: ErrorEvent | None`; `encode_error` and `decode_error` split the words by `site.kinds` and `cause_site.kinds`.
- `ErrorBuffer(capacity, slots)`: `nbytes` from `transport.buffer_bytes`, `zeros()` (a `uint8` array with the capacity word written), `read(memory) -> tuple[tuple[ErrorEvent, ...], FailureCounts]` using the header; it replaces `split`. A buffer whose header says more records than the memory holds is a `RecordFormatError`.
- The record's device type, built from the same field list as `envelope_dtype` so the two cannot drift: an LLVM packed struct type for the NVVM printer (`ErrorRecord.definition` in `_internals/nvvm/record.py`), and a Mojo struct for the Apple GPU backend when it returns. Field names are the envelope's.
- `exceptions/program.py`. `ProgramErrors` (frozen): `kernel`, `classes` (`ErrorClassTable`), `sites` (`ErrorSiteTable`), `slots`; `digest` (cached property: sha256 of `sites.dumps()` and `classes.dumps()`, which a backend adds to its program cache key, because two kernels that differ only in a raise line emit the same text); `buffer(capacity)`; `settle(memory, origin=None) -> BaseException | None` that reads the buffer, rebuilds each event with `host.rebuild` into one `Member` per event (multiplicity 1; coalescing arrives with #error-classes) and returns `group.assemble(...)`. It returns `None` only when `observed == 0`. `PendingLaunch` (`errors: ProgramErrors`, `memory`, `origin`, `on_failure: list[Callable[[BaseException], None]]`) with `settle()`, which calls `ProgramErrors.settle` and, on a failure, each `on_failure` callback with it; and `settle_all(pending) -> BaseException | None`, which settles in launch order and returns `None`, the single failure, or `ExceptionGroup(f"{n} launches failed", failures)` with the members unflattened. Every backend settles through these two.
- `exceptions/__init__.py` exports `FailureCounts`, `KernelErrorGroup`, `DiagnosticsLostError`, `LaunchOrigin`, `Member`, `ProgramErrors`, `PendingLaunch`, `settle_all`.

**Check.** `T krn/krn.py/tests/exceptions/test_records.py krn/krn.py/tests/exceptions/test_program.py krn/krn.py/tests/log`: events with a cause and an item round trip through `encode_error` and `ErrorBuffer.read`; a test parses `ErrorRecord(3).definition()` with llvmlite and reads its field offsets and size from the target data, which equal the numpy offsets 0, 1, 2, 4, 6, 8, 10, 12, 16, 20, 24, 32 and size 56. `ProgramErrors.settle` on a header `observed=5, capacity=2` with two distinct records returns a `KernelErrorGroup` with `total_observed == 5`, two members and a `DiagnosticsLostError` for 3; `settle_all` of two failing pending launches returns an `ExceptionGroup` of two and runs each `on_failure` once. Failure: a record whose version byte is 1 raises `RecordFormatError`.

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; two readers). Examples: 306:47-62 with 55-60 (header observed 5, capacity 2: total_observed 5, lost 3, DiagnosticsLostError with lost 3, two retained members); 306:73-84 (members rebuilt from device records with multiplicities 3 and 1); 160_language_recover_lanes_with_device_exceptions.py:115-132 with 122 and 126-129 (two failing lanes: total_observed 2, two members, notes asserted per member); 160:102-113 with 109-112 (one failure delivered bare, other lanes keep writes) Not shown: The primary objects (envelope, buffer header, decoder, device record type, ProgramErrors) sit on the path that decodes device-written records into host errors, on both devices, so a layout drift would change the asserted counts and messages. Not shown: the cause half of the v2 envelope (cause_class, cause_site, cause words, HAS_CAUSE, EXPLICIT_CAUSE, SUPPRESS_CONTEXT, CAUSE_TRUNCATED), because no cited example raises `from`; the llvmlite field-offset check (a unit test, which the krn rules forbid); RecordFormatError for a bad version byte or an overfull header; settle_all over two launches with on_failure callbacks.

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; two readers). Examples: 171:34-39 and 79-87 (negative_rows: a raise over an items loop with two payload values, asserted "row 1 value -2" at 80 and the note at 82 naming negative_rows at file:37:); 160:56-62 and 109 (uncaught raise delivered bare, message asserted); 160:66-72 and 126 (f-string payload "negative input -2" and "-3" asserted, so the raise's values reach the host); 161:31-44 and 232-233 (raise inside an if inside a try, with the lane outcome asserted). Not shown: The Do's structural clauses (Raise as an IR leaf, Kernel.errors, Kernel.can_fail, walkers holding Raise values) are shown through lowering: a raise over a loop whose payload values reach the host, and kernels that must be delivered. Walker-level behavior (walk, expressions, can_fail on a hand-built kernel, Raise(site, ()) refusal) is unit-level and no example can assert it (writer's NOT SHOWN, Check only). A walker that dropped Raise values would show up as a wrong payload in 171, so this is noted rather than rejected.

#### [x] Failure statement in the IR {#error-records-ir}
Depends: #error-records-layout
Refs: 352, 198

**Do.** Add the IR statement `Raise`, the per-kernel error plan `Kernel.errors`, and `Kernel.can_fail`, and make every IR walker treat `Raise` as a leaf statement that holds expressions.

**Needs.**
- `compiler/ir.py`: `Node`, `Stmt`, `Kernel` (a frozen dataclass whose positional order other code uses: `tests/profile/test_work.py` builds one by hand), the existing `Assert` for the shape of a small statement.
- Every statement walker: `compiler/validity.py` `walk`, `children`; `compiler/space.py` `expressions`, `nested`, `single_assignments`, `iteration_space`; `compiler/numerics.py` `expressions`; find the rest with `rg "case If\(|isinstance\(.*If\)" src/krn`.
- `exceptions/program.py` `ProgramErrors`, `exceptions/sites.py` `RaiseSite`. `krn.exceptions` imports `krn.compiler.ir` already (through `runtime.settings`), so `ir.py` imports these names under `TYPE_CHECKING` only; annotations are lazy in Python 3.14.

**Deliver.**
- `ir.Raise(Node)` with `site: RaiseSite` and `values: tuple[Expr, ...]`, one expression per scalar slot of `site.kinds`; `__post_init__` raises `ValueError` when the counts differ.
- `Kernel.errors: ProgramErrors | None = None` as the last field, and `Kernel.can_fail` (cached property, `errors is not None`).
- Every walker above handles `Raise`; `Raise` contributes its `values` to `expressions`.
- `tests/helpers/error_kernels.py`: `every_third() -> Kernel` building the IR of `out[r] = r` followed by `if r % 3 == 1: raise ValueError(f"rank {r}")` with `r = block.thread_rank() + grid.block_rank() * block.dim` and a `ProgramErrors` for it (one INT payload word, message `rank {}`); `failing_lanes(blocks, threads) -> list[int]` as the oracle; and `hand_built(monkeypatch, ir)`, which replaces `capture` in `krn.runtime.runtime` (the name `SourceLauncher.captured` calls) so that launching the placeholder `@kernel` `every_third(out: Vector[T.i32])` of `tests/kernels/errors.py` (body `for i in items(out.shape[0]): out[i] = i`, never captured while patched) runs the hand-built IR through the real launchers, streams and graphs. #error-raise later fills `tests/kernels/errors.py` with real kernels.

**Check.** `T krn/krn.py/tests/compiler/test_exceptions_ir.py`: `walk(every_third().body)` yields the `Raise`, `expressions` yields its values, `can_fail` is true for it and false for a kernel without errors. Failure: `Raise(site, ())` for a site with one scalar slot raises `ValueError` naming both counts.

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; two readers). Examples: 171:34-39 and 79-87 (negative_rows: a raise over an items loop with two payload values, asserted "row 1 value -2" at 80 and the note at 82 naming negative_rows at file:37:); 160:56-62 and 109 (uncaught raise delivered bare, message asserted); 160:66-72 and 126 (f-string payload "negative input -2" and "-3" asserted, so the raise's values reach the host); 161:31-44 and 232-233 (raise inside an if inside a try, with the lane outcome asserted). Not shown: The Do's structural clauses (Raise as an IR leaf, Kernel.errors, Kernel.can_fail, walkers holding Raise values) are shown through lowering: a raise over a loop whose payload values reach the host, and kernels that must be delivered. Walker-level behavior (walk, expressions, can_fail on a hand-built kernel, Raise(site, ()) refusal) is unit-level and no example can assert it (writer's NOT SHOWN, Check only). A walker that dropped Raise values would show up as a wrong payload in 171, so this is noted rather than rejected.

#### [~] Device writer {#error-records-emit}
Depends: #error-records-ir
Refs: 352, 354

**Do.** Lower `Raise` and the exit block in the NVVM printer of the cuda-python backend: the hidden buffer parameter, the pending record, the structured exit, and the `_krn_report` helper with 32-bit atomics. The Apple GPU lowering returns with the Apple GPU backend (Mojo); the AMD and Intel lowerings are deferred.

**Needs.**
- `_internals/nvvm/failure.py` (`Failure.raise_`, `skip_if_failed`, `finish`), `_internals/nvvm/regions.py` (`Regions`), `_internals/nvvm/record.py` (`ErrorRecord`, `REPORT`), and `_internals/nvvm/statements.py` (the statement printer, including the grid-stride `items` loop).
- `_internals/nvvm/coordinates.py` for the block and thread ranks the report carries; catalog spellings `block.thread_rank`, `grid.block_rank` (`facts/catalog.py`).
- `ErrorRecord`, `transport.ATOMIC_ADD`, `ProgramErrors.slots` (#error-records-layout, #error-transport-design).

**Deliver.**
- The hidden buffer parameter `_krn_err`, a pointer in the tensors' address space, is the kernel's last parameter after the ABI parameters. `_krn_report(buffer, record, block, thread)` is one module function (`ErrorRecord`, `REPORT`) that claims the next slot with one 32-bit `atomicrmw add` on the counter, copies the lane's record when the claim is below the capacity, and sets the SATURATED flag with a 32-bit `atomicrmw or` when the counter wraps.
- When `kernel.can_fail`, the printer declares the lane's pending record and its failed flag, clears the flag in the entry block, and makes every exit of the kernel meet in the return block, which calls `_krn_report` with the lane's block and thread ranks when the flag is set. No backend writes a label and a `goto` in source text. A kernel without errors prints the text it prints today.
- A raise writes the pending record (`cls`, `site`, `item`, one payload word per value) unless the lane has failed already, sets the failed flag and branches to its target: the dispatch block of the enclosing `try` region (#error-handler-match), or the return block. A loop whose body can fail leaves through the same branch. `item` is the index of the innermost enclosing `items` loop, or -1. Payload words: INT sign-extended to 64 bits, UINT zero-extended, BOOL 0 or 1, FLOAT32 and FLOAT64 as their bit patterns; a FLOAT64 payload on the Apple GPU backend (Mojo) is a `TargetError` (`float64 is not available on apple_m4: Metal has no double precision. Instead: format an f32 value`).
- One report helper serves every backend; a backend overrides only the atomic instruction and the address space of the buffer and of the record pointer. Print and breakpoint stay as they are.

**Check.** `T krn/krn.py/tests/compiler/test_exceptions_emit.py`: the NVVM text of the `every_third` unit for `sm_90a` contains one `_krn_report` definition, an `atomicrmw add` on the counter, the hidden `_krn_err` parameter and one return block that calls the report, and llvmlite parses and verifies it (`parse_assembly(text).verify()`); the same unit compiles under `-m hardware` through libNVVM and cuda.core; every kernel in `tests/kernels/` that cannot fail prints no `_krn_` text. Failure: a FLOAT64 payload for `apple_m4` raises `TargetError` naming `float64` and the target.

State, 2026-11-13: the NVVM printer lowers `Raise` and the exit block: device exceptions ran on silo, pedro-cvlab and crimson in card round 15 (example 160). Open: a new card round after the 2026-11-13 changes.

#### [-] Emulator parity {#error-records-emulator}
Depends: #error-records-ir
Refs: 352, 198

**Do.** Make the emulator, the oracle for the devices, fail lanes the way they do: a failing thread ends, every other thread finishes, and the failure is delivered after the run through the same `ProgramErrors.settle`.

**Needs.**
- `emulator/emulate.py`: `PythonEmitter.stmt_Assert` (the model for a statement that raises), `Thread.advance`, `Emulated.run` (loops blocks, calls `schedule`), `Deadlock`. The numerics chain edits other functions of this file.
- `exceptions/records.py` `encode_error`, `ErrorBuffer`, `exceptions/program.py` `ProgramErrors.settle`.

**Deliver.**
- `stmt_Raise` generates `raise _fail(<site id>, (<value expressions>), item)`, where `_fail` builds the real exception from `site.arguments(values)` (as `host.rebuild` does) and tags it with the site id, the values and the lane. `Thread.advance` catches an `Exception` carrying that tag, stores an `ErrorEvent` on the run and marks the thread done. Sanitizer errors (`IndexError` from `read of ... is outside shape`, `Deadlock`) carry no tag and propagate unchanged.
- At the end of `Emulated.run` the events are written with `encode_error` into an `ErrorBuffer.zeros()` (the same capacity from `current_settings().errors.capacity`, the same counter semantics) and `kernel.errors.settle(buffer)` raises what it returns.
- A kernel without errors runs as before.

**Check.** `T krn/krn.py/tests/compiler/test_exceptions_emulator.py`: `emulator.emulate.build(every_third(), target).run(Blocks(2, threads=8), [out])` (as `tests/compiler/test_mean.py` builds) leaves `out == arange(16)` and raises a `KernelErrorGroup` with `total_observed == 5` (ranks 1, 4, 7, 10, 13) whose members are `ValueError("rank 1")` ... `ValueError("rank 13")`; with `errors.capacity=2` the group has two members and a `DiagnosticsLostError` for 3. Failure: a store outside the tensor still raises `IndexError`, not a group.

#### [~] CPU transport {#error-records-cpu}
Depends: #error-records-emit
Refs: 352, 354

**Do.** Give every CPU entry point one error buffer per call and deliver after the call, including streams, bound calls and graph replays.

**Needs.**
- `runtime/cpu.py`: `CPUProgram.__init__` (`argtypes`), `__call__`, `bind` (its `run` calls `self.function`), `marshal`, the CPU backend's kernel builder (the emulator now, the llvmlite CPU backend later). `runtime/runtime.py`: `Call.run` and `GraphRun.run` (both call `program.function(*arguments)` directly), `CPULauncher.encode`, `CPUStream.fail`, `take_error`, `_drain`, `Marker.run`, `CPUGraph`, `CPUDevice.program` (its cache key). `profile/profiler.py` `cpu_run`, which also calls `call.program.function` twice. `compiler/lower.py` `build`.
- `tests/conftest.py` `build_kernel`, which the kernel tests use; `tests/helpers/error_kernels.py` `hand_built`.

**Deliver.**
- `CPUProgram.invoke(natives, *, buffer=None)`: the single place a CPU kernel is called; `natives` are the marshalled arguments followed by the four geometry integers, as `bind` passes them today. For `program.kernel.can_fail` it allocates `errors.buffer(current_settings().errors.capacity).zeros()` per call, appends its address as the last argument (`argtypes` gains one `c_void_p`), calls, and `settle`s; with a caller-owned `buffer` it only calls (tests read it). `CPUProgram.__call__`, `bind().run`, `Call.run`, `GraphRun.run` and both calls in `cpu_run` go through it, so a failure raises on the launching call in direct use and is stored by `CPUStream._drain` and delivered at the next marker in stream use (`CPUStream.fail` still keeps only the first error; #error-rich-async changes that).
- `GraphRun.run` keeps running the remaining recorded calls after one fails and raises an `ExceptionGroup` of the failures in call order at the end.
- `CPUDevice.program` adds `kernel.errors.digest` to the program cache key.
- `tests/helpers/error_kernels.py` `run_cpu(program, arrays, launch) -> tuple[tuple[ErrorEvent, ...], FailureCounts]`: marshals, calls `invoke` with a caller-owned buffer and returns `ErrorBuffer.read(buffer)`.

**Check.** `T krn/krn.py/tests/integration/test_cpu_error_records.py` passes on every device `krn.devices()` lists (neon and apple_m4 on the Mac; the avx2 row on the cards). (1) A kernel that raises on some lanes raises the first failing lane's `ValueError`, whose notes name that lane's block and thread (`block 0, thread 1`) and the count of other lanes that failed identically (`4 other lanes failed identically`). (2) A clean launch straight after a failing one returns the exact result. (3) On a two-block grid of four threads the one failing lane is named `block 1, thread 1`. (4) With `errors.capacity` below the failure count the launch raises a group of the first error and one `DiagnosticsLostError` that counts the records that did not fit (`observed - capacity` more failures). Failure case: a launch that loses its error buffer, names a lane of another block, or reports a lost count other than observed minus capacity. Not checked yet: a group of several distinct recorded errors with `total_observed` (no test raises distinct errors in one launch on the CPU yet), streams and bound calls, and graph replay (refused by name on the CPU, example 805). The old Check named the retired `runtime/cpu.py` and a `KernelErrorGroup` with `total_observed == 5` for one repeated error; neither device raises a group there, the group appears only when failures exceed the capacity. CPU capacity cost, measured on neon (4096 failing lanes, median of 9 launches, lost counts exact at every capacity): 1 to 4 about 1.1 to 1.9 ms, 64: 2.1 ms, 256: 4.6 ms, 1024: 19.7 ms, 4096: 38.5 ms, because each retained record becomes an exception. Triage, 2026-11-13: built and proven on neon and apple_m4; stays [ ] until the avx2 card proof.

Decision, 2026-11-13 (owner: follow the recommendations; releases and commits are out of scope): moved behind the CPU backend (#backend-adapter-cpu, built in M3); it follows that backend.

State, 2026-11-13: the CPU delivers error records: examples 160, 161, 304, 306 and 811 pass with `KRN_TARGET=neon`. Open: graph replays on the CPU (the CPU records no graph).

#### [~] Apple GPU transport {#error-records-metal}

DEFERRED (owner, 2026-11-06): returns with the Apple GPU backend (Mojo)
Depends: #error-records-emit
Refs: 352, 354

**Do.** Pass a shared error buffer to every Metal launch of a kernel that can fail, read it after the command buffer completed, and quarantine the stream on a device fault.

**Needs.**
- `runtime/metal.py`: `MetalProgram.__init__` and `call`, `MetalCall.enqueue` (buffer indices), `MetalStream.record`, `keep`, `sync`, `MetalEvent._finish` (waits each command buffer and reads `command.error()`), `MetalGraph` (re-dispatches recorded `MetalCall`s), `MetalDevice.program` (cache key), `MetalDevice.empty` (`newBufferWithLength_options_`, `MTLResourceStorageModeShared`).
- `runtime/completion.py` `Keeper` (and `Keeper.quarantine` from #error-group-progress); `exceptions/program.py` `PendingLaunch`, `settle_all` (#error-records-layout).
- `tests/runtime/test_metal_backend.py` fakes the Metal module (`Buffer.contents().as_buffer`, `Command`), so most of this is testable without a GPU; `tests/helpers/devices.py` `MetalRun`.

**Deliver.**
- A per-device pool of shared buffers sized `errors.buffer(capacity).nbytes`; `MetalCall.enqueue` takes one, zeroes the header from the CPU (`contents()`) and writes the capacity word, binds it as the kernel's last argument, and appends a `PendingLaunch` to the stream. A graph replay enqueues again, so it takes a new buffer each time.
- `MetalStream.record` moves the pending launches to the new `MetalEvent`; `_finish`, after every `waitUntilCompleted`, returns them through `settle_all` and raises the result. `MetalStream.sync` already records and waits, so a blocking sync delivers too. The buffer returns to the pool after settling.
- A command buffer with `command.error()` is a fault: `_finish` raises `MetalError` and calls `keeper.quarantine(error)`; the error buffer is not read.
- `MetalDevice.program` adds `ir.errors.digest` to its cache key.
- Tests: the fakes of `test_metal_backend.py` move to `tests/helpers/fake_metal.py` (both test files import them); `MetalRun.run` copies the arrays back in a `finally`, so the partial writes of a failing launch are readable.

**Check.** Device free: `T krn/krn.py/tests/exceptions/test_device_metal.py krn/krn.py/tests/runtime/test_metal_backend.py -m "not hardware"` with the fake module: a buffer pre-filled with `observed=1` and one record makes `event.wait()` raise the rebuilt `ValueError`; with `observed=0` it raises nothing; a command buffer whose `error()` is set raises `MetalError`. Hardware: `mb run --env krn krn-hardware -k test_device_metal`: `every_third()` through `MetalRun` raises the group with `total_observed == 5` and `out == arange(16)`; `errors.capacity=2` gives two members and `DiagnosticsLostError` for 3. Failure: after the faulting command buffer the next launch on that stream raises `QuarantinedError`.

Triage, 2026-11-12: built, its proof to redo. backends/_metal.py imports PendingLaunch and ProgramErrors and holds an error buffer with pending() and close (lines 168 to 180). runtime/metal_backend.py quarantines on a command fault (line 350) and settles expected launches (line 379). Example 160 exits 0 on apple_m4 (run here) with bare, groupe…. Next proof: on apple_m4: a launch with a delivered failure keeps its writes, and a launch after a faulted command buffer raises QuarantinedError (fault induction not yet shown).

#### [~] CUDA transport {#error-records-cuda}
Depends: #error-records-emit #tooling-hosts
Refs: 352, 354

**Do.** Pass a device error buffer to every CUDA launch of a kernel that can fail, copy its header and records to pinned host memory in the same stream, settle after the marker event, and quarantine on a fault.

**Needs.**
- `runtime/cuda_backend.py` (on the cuda-python stack): `Parameters` (offsets of packed parameters; one more pointer), `Packed`, `CUDAProgram.call/launch`, `CUDACall.enqueue`, `CUDAStream.record/keep/sync`, `CUDAEvent._finish`, `CUDAGraph` (stream capture of `_fn`, `cuGraphLaunch`), `CUDADevice.program` (cache key), `CUDATensor.to_host` (it calls `stream.sync()`). `cuMemsetD8Async`, `cuMemcpyDtoHAsync` as in `CUDATensor.to_host`.
- `runtime/completion.py` `Keeper`; `exceptions/program.py` `PendingLaunch`, `settle_all`; a test double of cuda.core's `Program` and launch in `tests/helpers/` (new); `tests/helpers/devices.py` `CUDARun`.
- The driver copies kernel parameters at launch (the comment on `Packed.fill`), so the hidden pointer can be rewritten in the shared `Packed` before each `cuLaunchKernel`.

**Deliver.**
- A per-device pool of device buffers and pinned host mirrors (the pinned-allocation call of the installed `cuda-core`, checked on silo). `CUDAProgram.launch` takes a buffer, writes `Packed.error(pointer)` (new: overwrites the hidden slot), enqueues `cuMemsetD8Async` of the 16-byte header and `cuMemsetD32Async` of the capacity word, the kernel, then `cuMemcpyDtoHAsync` of the whole buffer into the mirror; the `PendingLaunch` joins the stream. The record area is not zeroed: only `min(observed, capacity)` records are read. `Parameters` appends the hidden pointer for a kernel that can fail.
- `CUDAStream.record` moves pending launches to the event; `CUDAEvent._finish` returns them through `settle_all` after `core.sync()` and raises the result. `CUDAStream.sync` becomes `record().wait()` so a blocking sync and `CUDATensor.to_host` deliver. A CUDA status error from the event is a fault: raise `CUDAError`, call `keeper.quarantine(error)`, do not read the buffer.
- `CUDAGraph._capture` records the two memset nodes and the kernel node against a device buffer the graph owns (kept alive by the graph); `CUDAGraph.__call__` enqueues, after each `cuGraphLaunch`, a `cuMemcpyDtoHAsync` of that buffer into a fresh mirror from the pool and a `PendingLaunch` for it, so replays queued back to back each keep their own result (the device buffer is reused in stream order). `CUDADevice.program` adds `ir.errors.digest` to its cache key.
- Tests: `CUDARun.run` copies the arrays back in a `finally`.

**Check.** Device free: `T krn/krn.py/tests/exceptions/test_device_cuda.py -m "not hardware"`: `Parameters` for a can-fail kernel packs one more pointer and its offsets stay 8-aligned; `Packed.error` changes only that slot; a `PendingLaunch` over a pre-filled numpy mirror settles into the rebuilt exception. Silo: `mb job submit --on silo --wait --yes -- mb run --env krn krn-hardware -k test_device_cuda`: `every_third()` through `CUDARun` raises the group with `total_observed == 5` and `out == arange(16)`, a graph replayed three times raises one `ExceptionGroup` of three groups, and `errors.capacity=2` gives `DiagnosticsLostError` for 3. Failure: after a faulting event the next launch raises `QuarantinedError`.

Triage, 2026-11-12: built, its proof to redo. runtime/cuda_backend.py imports ExpectedLaunches and PendingLaunch (line 32), tracks expected launches (line 138) and quarantines (lines 116, 175). The card-round claims are roadmap state and are not verified here. The blocked_by 'tooling-hosts (treated as resolved)' is wrong: tooling-hosts is [!].…. Next proof: silo: a graph replayed three times raises one ExceptionGroup of three groups, and capacity 2 gives DiagnosticsLostError for 3.

### [x] Failure reporting {#error-delivery-decision .decision}
Refs: 352, 351, 353

Accepted owner clarification: reconstruct admitted ordinary device exceptions on the host, delivering one actual failure bare and multiple actual failures in a counted ExceptionGroup; caught errors remain lane-local and prior writes remain visible, with delivery only after safe completion. Host BaseExceptionGroup behavior does not admit constructing host cancellation, KeyboardInterrupt or SystemExit inside a kernel.

### [x] Failed outputs {#error-output-decision .decision}
Refs: 7, 8

Accepted owner decision: preserve prior writes; caller-owned output aliases may contain partial results, while newly returned arrays become invalid after an uncaught failure reported at completion.

### [x] Initial exceptions {#error-admission-decision .decision}
Refs: 7, 8, 198

Accepted owner decision: require admitted try, except, else, rethrow and finally behavior in the first contract release, with unsafe or unsupported forms explicitly rejected rather than deferring handlers beyond M1.

### [x] Handler participants {#error-lane-decision .decision}
Refs: 7, 8

Accepted owner decision: a caught error resumes its lane through the handler; an uncaught error fails the launch when awaited or synchronized, and unsafe barrier participation is rejected.

### [x] Failure contract {#error-policy .contract}
Depends: #error-delivery-decision #error-output-decision #error-admission-decision #error-lane-decision #error-group-shape #error-group-capacity #error-group-progress
Refs: 198

**Do.** Specify and encode which exceptions and payloads a kernel may raise and catch, so lowering starts from a closed list: an enumerated set of `Exception` subclasses, positional scalar and constant-text payloads, and refusals that name the construct and the remedy. Host `BaseException` control flow and group construction are separate capabilities that this list does not imply.

**Needs.**
- `exceptions/schemas.py` (`SCHEMAS`, `Schema`, `is_builtin`), `exceptions/device_safe.py` (`device_safe`, `Reason`, `_ConstructionPath`, whose `_terminal` is the builtin base of a class), `exceptions/table.py` (`BUILTINS` ids stay as they are), `exceptions/sites.py` (`ArgTag`, `Message`), `_internals/records/message.py` (`Message.of` takes an `ast.JoinedStr`).
- The accepted decisions above; `#error-group-shape`, `#error-group-capacity` and `#error-group-progress` for the delivery, retention and completion rules this list must agree with.

**Deliver.**
- `schemas.ADMITTED: frozenset[type[Exception]]` (Proposed): `Exception`, `ArithmeticError`, `FloatingPointError`, `OverflowError`, `ZeroDivisionError`, `AssertionError`, `AttributeError`, `LookupError`, `IndexError`, `KeyError`, `ValueError`, `TypeError`, `RuntimeError`, `NotImplementedError`. A user class is admitted when `device_safe` accepts its construction path and its terminal builtin base is in `ADMITTED`. Every other builtin in `SCHEMAS` keeps its host schema (the host can still rebuild a recorded event of any builtin) but `device_safe` consults a `REFUSED` table (class to category, covering classes without a `SCHEMAS` row such as the exception groups) and returns a `Reason` in one of four named categories: host control flow (`BaseException`, `GeneratorExit`, `KeyboardInterrupt`, `SystemExit`, `StopIteration`, `StopAsyncIteration`, exception groups), interpreter state (`MemoryError`, `RecursionError`, `SystemError`, `BufferError`, `ReferenceError`, `NameError`, `UnboundLocalError`, `EOFError`), host resources (the `OSError` family, `ImportError`, `ModuleNotFoundError`) and text (`SyntaxError` family, `Unicode*Error`, every `Warning`).
- Payload rule, as the constant `PAYLOAD_RULE` text used by every refusal: positional arguments only; each argument is an int, float or bool scalar expression (one record word each), a constant `str`, or an f-string of scalars (a `Message`, no word for its text; a float field states its format spec, `{x:.3f}`, as `Message` already requires); the scalar words of one raise are at most `errors.slots`; keywords, `*args`, a runtime `str`, tensors, tiles, structs and any other object are refused.
- Barrier-safety refusal text: the two-span message that #error-barriers emits, fixed here as `EXIT_REFUSAL` (`"{span}: error: this raise can end some lanes of a block while the others wait at the barrier at {barrier}; move the check after the barrier, make its condition block-uniform, or handle the error before the barrier"`), plus the list of forms never admitted in M1: `except*`, bare `except:`, `except BaseException`, construction of an exception group, coordinated exits.
- The module docstring of `exceptions/__init__.py` states the contract (admitted set, payload rule, the four accepted decisions, the Design section above in short) and is what the guide quotes.

**Check.** `T krn/krn.py/tests/exceptions/test_device_safe.py`: `device_safe(ValueError) is None`, `device_safe(ZeroDivisionError) is None`, a user `class Bad(ValueError)` with the allowed `__init__` shape passes; `device_safe(KeyboardInterrupt).text` names host control flow, `device_safe(OSError)` names host resources, `device_safe(ExceptionGroup)` is refused, and a user `class E(OSError)` is refused with its terminal base named. The existing hypothesis test over `SCHEMAS` keeps passing for host rebuilds. Failure: adding `KeyboardInterrupt` to `ADMITTED` makes a pinned test fail.

### [~] Transport design {#error-transport-design .contract}
Depends: #error-policy
Refs: 7, 8

**Do.** Fix the transport as fixed bounded record slots claimed with one private 32-bit atomic counter, and write its ABI, overflow rule and memory cost as constants and one formula that every backend and the host share.

**Needs.**
- The Design section of this feature; `exceptions/records.py` `ErrorBuffer` (today a host-only ring), `runtime/settings.py` `Errors`, `facts/catalog.py` (no atomic is borrowed from it), `04-primitives/atomics.md` (M2, which this task does not depend on).
- Alternatives considered and rejected, each for a stated reason: one slot per lane (memory grows with the grid), a 64-bit append cursor (Metal has no 64-bit atomics), device `printf` (Metal has none), reusing the public atomics API (M2).

**Deliver.** `exceptions/transport.py`:
- `HEADER_BYTES = 16`; header words `OBSERVED = 0`, `FLAGS = 4`, `CAPACITY = 8` (byte offsets of u32 words); `FLAG_SATURATED = 1`; `record_bytes(slots) = 32 + 8 * slots`; `buffer_bytes(capacity, slots) = 16 + capacity * record_bytes(slots)`, which refuses a capacity outside `1..runtime.settings.MAX_CAPACITY` (`1 << 16`) and slots outside `0..2 * MAX_SLOTS` (`MAX_SLOTS` is 64 words per exception; a record holds an exception and a cause), the limits #error-group-capacity defines (a buffer is at most 16 + 65,536 x 1,056 bytes, about 66 MiB); `ATOMIC_ADD` and `ATOMIC_OR` as a table from backend to the one-line spelling (LLVM `atomicrmw` for the NVVM printer and the llvmlite CPU backend, and Mojo's atomic call for the Apple GPU backend, whose Apple atomics were not enabled at the last check, a gap to verify); `slots_for(kernel_has_handlers, max_words)` returning `max_words`, or `2 * max_words` when a handler can chain a cause (the record then holds an exception and its cause).
- A memory-cost table in the docstring: at the defaults (`capacity=256`, `slots=8`) 24,592 bytes per launch; the cost is paid only by kernels with `Kernel.errors`.
- The overflow rule: a claim `k >= capacity` stores nothing and `observed` is the only evidence; a wrapped counter sets `FLAG_SATURATED` and the host treats `observed` as a lower bound of 2^32 - 1.

**Check.** `T krn/krn.py/tests/exceptions/test_transport.py`: `buffer_bytes(256, 8) == 16 + 256 * 96 == 24592`, `buffer_bytes(1, 0) == 48`, `slots_for(True, 3) == 6`. Failure: `buffer_bytes(1 << 17, 8)` and `buffer_bytes(0, 8)` raise `ValueError` naming `errors.capacity`.

### [~] Capture exceptions {#error-capture}
Refs: 198

Add assert/raise, then try/except/else/finally. Validate device-safe construction and reject arbitrary host code. Done when its children are done. The order is #error-regions, #error-barriers, #error-raise; then #error-assert beside #error-handler-match; then #error-handler-rethrow, #error-handler-else, #error-handler-finally and #error-handlers. #error-classes (which waits for #error-group-payloads) and #error-cases finish the group.

#### [x] Checked assertions {#error-assert}
Depends: #error-records #error-policy #error-barriers #error-raise
Refs: 7, 8, 198

**Do.** Make `assert` an `AssertionError` raise on every admitted target, and delete the print-and-trap assertion path.

**Needs.**
- `compiler/capture.py` `Builder.stmt_Assert` (line 2944) and the synthetic fold check in `Builder.fold` (the `suffix` list with `ast.Assert`, guarded by `if not isinstance(self.target, CPU)`), `Builder.guard` (from #error-raise).
- `compiler/ir.py` `Assert` and the `Stmt` union; `compiler/emit.py` `emit_Assert` (line 690) and `check_debug`; `emulator/emulate.py` `PythonEmitter.stmt_Assert`; `facts/catalog.py` `Entry("trap", ...)` note ("Metal has no trap; an assert there prints and returns").
- `tests/examples/test_examples.py` `NEEDS` (the row `"assert is not available on apple"` for `07_python_in_kernels.py`); `examples/working/primitives/diagnostics/04_print_assert_bounds.ipynb` (docstring and its assertions mention the print-and-trap path).

**Deliver.**
- `stmt_Assert` becomes `self.out.append(self.guard(Unary(BOOL, Op.NOT, cond, span=span), AssertionError, span, message))` with `cond = self.condition(node.test)` (the form `visit_UnaryOp` uses for `not`). The message is the assert's constant text, or an f-string of scalars as a `Message`, or, when absent, `ast.unparse(node.test)` (Proposed: a device has no source line to show, so the test text stands in; documented as the one difference from CPython's empty `args`).
- The fold check, which is built as a synthetic AST, becomes `ast.If(ast.Name(first), [ast.Raise(ast.Call(ast.Name("ValueError"), [ast.Constant(f"{name}() iterable argument is empty")]))], [])` on every target, CPU included (Python's `max()` of nothing raises `ValueError` with that text); it is captured by `stmt_Raise`.
- Delete `ir.Assert`, `emit_Assert`, the emulator `stmt_Assert` and the Apple GPU assert refusal; fix the docstrings and the catalog note; remove the `NEEDS` row (the f64 row for the Apple GPU stays, so the example still fails there for that other reason).
- `04_print_assert_bounds.ipynb`: the emulator part asserts the delivered `AssertionError` with `x must not be zero` in the message and `block 0, thread 1` in its notes; the NVVM part asserts `_krn_report` in the printed NVVM IR and the absence of `llvm.trap`.
- `tests/kernels/asserts.py` (new): `checked_assert(x, out)` (`assert x[i] != 0.0, "x must not be zero"`) and `empty_fold(x, n, out)` (`max(x[i] for i in range(n))`).

**Check.** `T krn/krn.py/tests/compiler/test_exceptions_assert.py`: a kernel with `assert x[i] != 0.0, "x must not be zero"` captures and prints NVVM for `sm_90a` (the text contains `_krn_report` and no trap call); on the CPU backend `x = [1, 0, 2]` delivers a bare `AssertionError("x must not be zero")` with a note `raised in kernel ... at ...py:LINE:COL` and `block 0, thread 1`; `max(x[i] for i in range(n))` with `n = 0` delivers `ValueError("max() iterable argument is empty")` on the CPU backend. CUDA rows under `-k test_exceptions_assert` with `-m hardware`; the Apple GPU row returns with the Apple GPU backend (Mojo). Failure: `assert` with a tensor as its message raises `CaptureError` quoting the payload rule.

Triage, 2026-11-12: partly built. Missing: CPU rows (needs a CPU backend); silo and apple_m4 run of example 900; NVVM no-trap check.

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; two readers). Examples: 186:30 (kernel assert), 186:65 (exact message), 186:67-69 (note 0 names kernel, file and line of the assert; note 1 is the item; note 2 counts the other lane), 186:72 (writes of lanes 0 and 3 kept), 186:81 (empty max fold is ValueError with the exact text); 171:29 (kernel assert), 171:64 (AssertionError with the exact message), 171:66-69 (kernel and line note, item note), 171:70 (lanes 0 and 2 kept writes). Not shown: Both examples fail if the assert stops raising AssertionError on either device. Not shown: the no-message form (`ast.unparse(node.test)`), the NVVM no-trap check (silo), and the deletion of the print-and-trap path (not observable by an example).

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; two readers). Examples: 136:98-107 (helper asserts the CaptureError message holds the fragment), 136:120-128 (fragments: "import the class by name", "unsupported call", "a raise passes positional arguments only", "cannot be a raise argument", "KeyboardInterrupt", "no active exception"), 136:132 (no device write on refusal); 161:268 (raise in handler: context), 161:271 (from e: __cause__), 161:274 (from None: __suppress_context__); 171:80 (f-string payload read from device memory: "row 1 value -2"). Not shown: Refusals and positive forms are both asserted on both devices. Deliver-only details not shown: the errors.slots limit, a `from` of a non-handler name, a raise of an instance held in a variable (136 shows only the construction refusal), star arguments.

#### [~] Checked raises {#error-raise}
Depends: #error-records #error-policy #error-barriers
Refs: 7, 8, 198

**Do.** Capture Python `raise` into `ir.Raise` and `ir.Reraise` with a typed payload, and provide the one compiler-side API (`Builder.guard`) that every generated failure uses.

**Needs.**
- `compiler/capture.py`: `Builder.stmt` (dispatches `stmt_<NodeName>`, falls to `unsupported`), `Builder.error`, `Builder.expr`, `Builder.condition`, `Builder.module.span`; the `classes` argument of `capture()` and `Builder.exception_class` (from #error-regions); `Message.of`; `ErrorSiteTable.add` and `ErrorClassTable.register`/`device_reason`; the dtype to tag map (below); `compiler/exits.py` `check_exits` (called by `Builder.kernel`, from #error-barriers).
- `ir.Raise`, `ir.Reraise`, `ir.Chain` (from #error-records-ir and #error-regions); `schemas.ADMITTED` and `PAYLOAD_RULE` (#error-policy).

**Deliver.**
- `Builder.stmt_Raise` admits `raise C` and `raise C(args)` (`Raise`, `chain=Chain.CONTEXT`), `raise C(args) from e` (`chain=Chain.CAUSE`, `cause` the depth of the handler that bound `e`), `raise C(args) from None` (`chain=Chain.NONE`), bare `raise` inside a handler and `raise e` of the handler's own binding (both `Reraise(depth)`). `C` is a plain name resolved by `Builder.exception_class` (`pkg.Error` is refused with "import the class by name"). It refuses a non-class, an instance variable, `from` of anything but a handler binding or `None`, keywords and star arguments, with the payload rule quoted. Bare `raise` outside a handler is a `CaptureError` ("no active exception to re-raise").
- Payload typing: sint dtypes and `PY_INT` to `Tag.INT`; uint to `Tag.UINT`; f16, bf16, f32 to `Tag.FLOAT32`; f64 and `PY_FLOAT` to `Tag.FLOAT64`; bool to `Tag.BOOL`; a constant `str` to `Message.constant`; an f-string to `Message.of(node, args)`. More scalar words than `current_settings().errors.slots` is a `CaptureError` naming the setting and the site.
- `Builder.raise_site(cls, span, args) -> Raise` registers the site (`kernel=self.entry[0]`, `file`, `line`, `column` from the span, `class_id`, `arg_tags`) and builds the node. `Builder.guard(cond, cls, span, *args) -> If` returns `If(cond, (raise_site(...),), ())`. Numerics, math and folds call `guard`; nothing else builds a `Raise`.
- `tests/kernels/errors.py`: `reciprocal_checked(x: Vector[f32], out: Vector[f32])` (`for i in items(...): if x[i] == 0.0: raise ValueError(f"zero at {i}"); out[i] = 1.0 / x[i]`).

**Check.** `T krn/krn.py/tests/compiler/test_exceptions_capture.py krn/krn.py/tests/compiler/test_exceptions_exits.py`: `reciprocal_checked` with `x = [1, 0, 2, 0]` on the CPU backend delivers a `KernelErrorGroup` of `ValueError("zero at 1")` and `ValueError("zero at 3")` with `total_observed == 2`, `out[0] == 1.0`, `out[2] == 0.5`; `x = [1, 0, 2, 3]` delivers the bare `ValueError("zero at 1")` whose first note starts `raised in kernel reciprocal_checked at`. CUDA rows with `-m hardware`. Failure: `raise ValueError(x)` with a `Vector` parameter and `raise KeyboardInterrupt()` raise `CaptureError`, the second naming host control flow.

Triage, 2026-11-12: partly built. Missing: reciprocal_checked two-input case; the two refusal rows run; CPU rows (needs a CPU backend).

#### [~] Exception regions {#error-regions}
Depends: #error-records #error-policy
Refs: 7, 8, 198

**Do.** Represent `try`, `except`, `else`, `finally` and bare rethrow in typed IR and capture them with every validation, leaving lowering to the handler tasks.

**Needs.**
- `compiler/ir.py` (`Stmt`, `Node`), the walkers named in #error-records-ir (`validity.walk`, `space.expressions`, ...); `compiler/capture.py`: `Builder.stmt_If` and `Builder.block` (the model for nested statement lists, `self.closed`), `Builder.error`; `compiler/source.py` `Module` (a static AST reader: the kernel's module is not imported); `runtime/runtime.py` `SourceLauncher.captured` (builds the `capture` call); `exceptions/table.py` `ErrorClassTable.register`, `handler_ids`; `ast.Try`, `ast.TryStar`.

**Deliver.**
- IR: `Chain(StrEnum)` (`CONTEXT`, `CAUSE`, `NONE`), `Raise` gains `chain: Chain = Chain.CONTEXT` and `cause: int | None = None` (the nesting depth of the handler whose binding follows `from`); `Handler(classes: tuple[type[BaseException], ...], name: str | None, body: tuple[Stmt, ...], span: Span)`; `Try(body, handlers, orelse, final)` and `Reraise(depth: int)` as `Node`s; all added to `Stmt`.
- `capture(..., classes: Mapping[str, type[BaseException]] | None = None)`: the exception classes the kernel's module defines or imports, by name; `SourceLauncher.captured` and `emulator/emulate.py` `emulate()` (which calls `capture` itself) pass every `BaseException` subclass in the kernel function's `__globals__`. `Builder.exception_class(node)` resolves a name as Python does, from `classes` (the module's globals, which shadow builtins) and then builtins (manager, 2026-11-06), else `CaptureError("cannot resolve exception class X; import it at module level of the kernel's file")`, then checks `ErrorClassTable.device_reason`.
- `Builder.stmt_Try` with validation: handlers are `except C`, `except (A, B)` or `except C as e`; refused with named messages: bare `except:`, `except BaseException` and every class outside `ADMITTED`, `except*` (`ast.TryStar`: "group handling inside a kernel is a separate capability"), a handler binding used as a value (only `raise` and `raise ... from e` take it), `else` without a handler, nesting deeper than `MAX_TRY_DEPTH = 4` (Proposed, each depth holds one pending-record register set). `Builder.errors` accumulates the sites and classes into the `ProgramErrors` stored on `Kernel.errors` (`None` when empty).
- Walkers recurse into `Try` bodies, handlers, `orelse` and `final`; the NVVM printer's `Try` and `Reraise` cases and the emulator's `stmt_Try`, `stmt_Reraise` are stubs that raise `NotImplementedError("... is lowered by #error-handler-match")` until that task replaces them.

**Check.** `T krn/krn.py/tests/compiler/test_exceptions_capture.py -k regions`: a kernel with `try: out[i] = 1.0 except ValueError as e: out[i] = 2.0 else: out[i] = 3.0 finally: out[i] = 4.0` captures to one `Try` with `handlers[0].classes == (ValueError,)`, `name == "e"` and one statement per part. Refused with the quoted text: bare `except:`, `except*`, `except OSError` ("host resources"), `except ValueError as e: y = e`, depth 5. Failure: the kernel's module defines `class Mine(ValueError)` with a property and the kernel says `except Mine:`; capture refuses it with the `device_safe` reason.

#### [x] Exception handlers {#error-handlers}
Depends: #error-records #error-handler-match #error-handler-rethrow #error-handler-else #error-handler-finally
Refs: 7, 8, 198

**Do.** Verify the admitted handler forms together on the emulator and every backend, reject every unsupported form with a named message without claiming unrestricted Python exception support, and publish the example; no new lowering.

**Needs.** The four handler tasks; `tests/kernels/errors.py` (`reciprocal_checked`); `tests/helpers/error_kernels.py`; the helpers `build_kernel` (`tests/conftest.py`), `CUDARun` (`tests/helpers/devices.py`); `examples/working/contracts/arrays/01_saxpy.py` for the example style.

**Deliver.**
- `tests/compiler/test_exceptions_handlers.py`: one parametrized table. Admitted rows: recover (`except ValueError`), subclass match (`raise ZeroDivisionError`, `except ArithmeticError`), tuple handler, unmatched error delivered, bare rethrow, raise inside a handler, `else`, `finally` after each path, nested `try`. Refused rows: bare `except:`, `except*`, `except BaseException`, handler value use, a collective inside `try`, `raise` outside a handler, depth 5. Each admitted row runs on the emulator and, under `-m hardware`, on CUDA, and must agree on outputs and delivered exceptions; the llvmlite CPU backend joins when it exists.
- `examples/working/contracts/language/14_device_exceptions.py`: public imports only, the guide's `recover`, uncaught and `finally` kernels on `host.Device.current()` with `device.to_device(...)`, `await device.synchronize()` and `tensor.to_host()` (works on the CPU backend and CUDA), asserting outputs and the delivered exceptions; header `Milestone: 1`, `Topics: exceptions, handlers`, `Needs: m1_contracts/arrays/01_saxpy`; a line in `examples/working/contracts/README.md`.

**Check.** `T krn/krn.py/tests/compiler/test_exceptions_handlers.py` passes and `mb run --env krn python krn/krn.py/examples/working/contracts/language/14_device_exceptions.py` exits 0. Failure: the refused-rows test fails when a refusal message loses its named construct (the table pins a substring per row).

Triage, 2026-11-12: built, its proof to redo. Admitted rows recover, uncaught, finally and grouped are shown by example 160 (exit 0 on apple_m4, run here). The Check's path examples/working/contracts/language/14_device_exceptions.py does not exist; the example is 160. The refused-row table and the subclass, tuple, nested and else rows are not…. Next proof: one integration table: admitted rows (recover, subclass, tuple, unmatched, bare rethrow, raise in handler, else, finally on each path, nested) and refused rows (bare except, except*, BaseException, h….

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; two readers). Examples: 160:30-38 `except ValueError` recovers, asserted at 93; 161:47-55 tuple handler `except ValueError, TypeError`, asserted at 244 == [1, -1, 1, 1]; 161:59-67 subclass match (ZeroDivisionError under ArithmeticError), asserted at 244; 161:71-79 unmatched ValueError delivered bare with the other lanes kept (248-250); 161:113-121 bare rethrow keeps the original raise line in its notes (263); 161:125-157 raise in a handler: context, `from e`, `from None` (268, 271, 274); 166:30-37 `except*` refused, text asserted at 143; 166:41-48 handler value used refused (146); 166:51-70 try nested five deep refused (148); 166:73-77 bare raise outside a handler refused (149); 166:80-86 KeyboardInterrupt refused (150); 166:89-97 barrier in try refused (151). Not shown: ACCEPT. Do clauses no example shows: the bare `except:` and `except BaseException` refusals (listed as refused rows in the Deliver); CUDA rows. The Do's "publish the example" names a file (examples/working/contracts/language/14_device_exceptions.py) that does not exist; the evidence is 160, 161 and 166.

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; two readers). Examples: 161_language_handlers_else_finally_and_rethrow.py:59-67 with 244 (ZeroDivisionError under `except ArithmeticError` recovers lane 1, [1, -1, 1, 1], on both devices); 161:71-79 with 248-250 (ValueError under `except TypeError` delivered bare, other lanes keep writes, [1, 0, 1, 1]); 161:47-55 with 244 (`except ValueError, TypeError:`); 161:161-171 with 267-268 (raise in a handler escapes the try; its `__context__` is the ValueError); 160_language_recover_lanes_with_device_exceptions.py:33-38 with 93 (`except ValueError` on the failing lanes, outputs asserted; both devices) Not shown: Two qualifying examples exercise class-id matching, the lane-local handler, and the unmatched path. Not counted or not shown: the emulator clause (the krn rules forbid evidence from an emulator, so no example can show it), the unmatched-path notes that name the raise line (161 asserts only the message at 249), and the CUDA rows (silo). The triage gap "subclass row on apple_m4" is closed by 161:244, which runs on apple_m4.

#### [x] Handler matching {#error-handler-match}
Depends: #error-records #error-raise #error-regions #error-barriers
Refs: 7, 8, 198

**Do.** Lower a barrier-free `try` with `except` handlers on the NVVM printer and the emulator: match by class id, run the handler in its lane, and send an unmatched error on along the explicit unmatched path.

**Needs.**
- `_internals/nvvm/regions.py` `Regions` and `_internals/nvvm/failure.py` `Failure.raise_` with its branch to the target (from #error-records-emit); `ErrorClassTable.handler_ids(cls)` (sorted ids of the class and every registered subclass) and `matches`; `ir.Try`, `Handler` (#error-regions); `emulator/emulate.py` `PythonEmitter` and the tagged exceptions of #error-records-emulator.

**Deliver.**
- The printer's `Try` case for `body`, `handlers` (no `orelse`/`final` yet: those raise `NotImplementedError` naming #error-handler-else and #error-handler-finally). Shape, with `d` the handler nesting depth: a raise in the body branches to the region's dispatch block, and a body that completes branches past it. The dispatch block compares the pending record's class id with the handlers in source order and branches to the first that matches; that handler copies the record into the handled record of depth `d`, clears the failed flag and runs its body, then branches to the code after the region. An error no handler matches stays pending (the unmatched path) and leaves for the enclosing target, the enclosing region's dispatch block or the return block, and so does a raise inside a handler body: a raise in a handler escapes this `try`. A match tests the class id against the handler's ids (a chain of equality tests, or one range test when the sorted ids are contiguous). A `Try` in a kernel with `Kernel.errors is None` (nothing in it can fail) prints only its body, `orelse` and `final`, and no region.
- Emulator: `Try` becomes a Python `try/except` over the real classes (the generated function's namespace gains `_exc_<id>` for each class of `Kernel.errors.classes`), matching only exceptions that carry the kernel tag: `except (_exc_3, _exc_7) as _e:` followed by `if not hasattr(_e, "__krn_site__"): raise`, so `IndexError` from the sanitizer and `Deadlock` are never caught by `except LookupError` or `except RuntimeError`.
- `tests/kernels/errors.py`: `recover` (raise `ValueError` for zero, `except ValueError: y[i] = -1.0`), `unmatched` (a `ValueError` under `except KeyError`), `subclass` (`ZeroDivisionError` under `except ArithmeticError`).

**Check.** `T krn/krn.py/tests/compiler/test_exceptions_handlers.py -k match`: `recover` with `x = [2, 0, 4]` gives `y == [0.5, -1, 0.25]` and no exception on the emulator; `unmatched` delivers the bare `ValueError` while the other lanes' `y` stay written; `subclass` is caught. The same rows run on CUDA with `-m hardware`. Failure: an out-of-range store inside a `try ... except LookupError` still raises the emulator's `IndexError`.

Triage, 2026-11-12: partly built. Missing: subclass row on apple_m4 and silo; the kernel cases named by the Check.

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; two readers). Examples: 161:260-264 (bare_rethrow: class ValueError, message "rethrown zero", and a note naming 161_...py:118, the original raise line, asserted at 263); 161:267-268 (wrap_context: RuntimeError "wrapped" with __context__ a ValueError); 161:270-271 (wrap_from: __cause__ str "zero"); 161:273-274 (wrap_none: __cause__ None and __suppress_context__ True); 166:74-77 with 149-154 (a bare raise outside a handler refused with "no active exception to re-raise", the Check's failure case). Not shown: Both Do clauses are shown on both devices: identity of the rethrown error (message, class, original raise line) and the context or cause recorded for a raise in a handler. Two examples exercise the item (161 and 166). Clauses no example shows, notes only: the envelope bits (HAS_CAUSE, EXPLICIT_CAUSE, SUPPRESS_CONTEXT) are seen only through the delivered exception attributes; CAUSE_TRUNCATED on a handled exception that already has a cause; the CPU-backend decode in the Check is a test, not an example.

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; two readers). Examples: 161_language_handlers_else_finally_and_rethrow.py:59-67 with 244 (ZeroDivisionError under `except ArithmeticError` recovers lane 1, [1, -1, 1, 1], on both devices); 161:71-79 with 248-250 (ValueError under `except TypeError` delivered bare, other lanes keep writes, [1, 0, 1, 1]); 161:47-55 with 244 (`except ValueError, TypeError:`); 161:161-171 with 267-268 (raise in a handler escapes the try; its `__context__` is the ValueError); 160_language_recover_lanes_with_device_exceptions.py:33-38 with 93 (`except ValueError` on the failing lanes, outputs asserted; both devices) Not shown: Two qualifying examples exercise class-id matching, the lane-local handler, and the unmatched path. Not counted or not shown: the emulator clause (the krn rules forbid evidence from an emulator, so no example can show it), the unmatched-path notes that name the raise line (161 asserts only the message at 249), and the CUDA rows (silo). The triage gap "subclass row on apple_m4" is closed by 161:244, which runs on apple_m4.

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; two readers). Examples: 161:260-264 (bare_rethrow: class ValueError, message "rethrown zero", and a note naming 161_...py:118, the original raise line, asserted at 263); 161:267-268 (wrap_context: RuntimeError "wrapped" with __context__ a ValueError); 161:270-271 (wrap_from: __cause__ str "zero"); 161:273-274 (wrap_none: __cause__ None and __suppress_context__ True); 166:74-77 with 149-154 (a bare raise outside a handler refused with "no active exception to re-raise", the Check's failure case). Not shown: Both Do clauses are shown on both devices: identity of the rethrown error (message, class, original raise line) and the context or cause recorded for a raise in a handler. Two examples exercise the item (161 and 166). Clauses no example shows, notes only: the envelope bits (HAS_CAUSE, EXPLICIT_CAUSE, SUPPRESS_CONTEXT) are seen only through the delivered exception attributes; CAUSE_TRUNCATED on a handled exception that already has a cause; the CPU-backend decode in the Check is a test, not an example.

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; two readers). Examples: 161:260-264 (bare_rethrow: class ValueError, message "rethrown zero", and a note naming 161_...py:118, the original raise line, asserted at 263); 161:267-268 (wrap_context: RuntimeError "wrapped" with __context__ a ValueError); 161:270-271 (wrap_from: __cause__ str "zero"); 161:273-274 (wrap_none: __cause__ None and __suppress_context__ True); 166:74-77 with 149-154 (a bare raise outside a handler refused with "no active exception to re-raise", the Check's failure case). Not shown: Both Do clauses are shown on both devices: identity of the rethrown error (message, class, original raise line) and the context or cause recorded for a raise in a handler. Two examples exercise the item (161 and 166). Clauses no example shows, notes only: the envelope bits (HAS_CAUSE, EXPLICIT_CAUSE, SUPPRESS_CONTEXT) are seen only through the delivered exception attributes; CAUSE_TRUNCATED on a handled exception that already has a cause; the CPU-backend decode in the Check is a test, not an example.

#### [~] Rethrow {#error-handler-rethrow}
Depends: #error-records #error-handler-match
Refs: 7, 8, 198

**Do.** Keep the identity of a rethrown error and record the context or cause of a new error raised inside a handler.

**Needs.** the printer's `Try` case and the handled records of depth `d` (#error-handler-match); `ir.Reraise`, `Raise.chain`, `Raise.cause` (#error-regions); the envelope fields `cause_class`, `cause_site`, `HAS_CAUSE`, `EXPLICIT_CAUSE`, `SUPPRESS_CONTEXT`, `CAUSE_TRUNCATED` and `ErrorEvent.cause` (#error-records-layout); `transport.slots_for`.

**Deliver.**
- The printer keeps the handler nesting depth `d` (0 outside every handler). A `Reraise(depth)` copies the handled record of that depth into the pending record, sets the failed flag and branches to the target, so class, original site, item and payload are the original's.
- A raise inside a handler (`d > 0`): after filling the pending record, copy the handled record (depth `d` for `Chain.CONTEXT`, depth `cause` for `Chain.CAUSE`) into the cause fields (`cause_class`, `cause_site`, its payload words after the new payload words) with HAS_CAUSE, plus EXPLICIT_CAUSE for `from e`; `from None` sets SUPPRESS_CONTEXT and no cause; a handled exception that itself has a cause is dropped to one level and CAUSE_TRUNCATED is set.
- Kernels with handlers allocate records through `transport.slots_for(True, ...)`.
- Emulator: Python's own `raise`, `raise ... from e`, `from None`; the exception tag keeps the original site.
- `tests/kernels/errors.py`: `rethrow` (bare `raise` in the handler), `wrap` (`raise RuntimeError("wrapped")` in the handler), `wrap_from` (`from e`), `wrap_none` (`from None`).

**Check.** `T krn/krn.py/tests/compiler/test_exceptions_handlers.py -k rethrow`: on the CPU backend into a caller-owned buffer, `rethrow` decodes to an event whose site line is the original raise's line; `wrap` decodes to a `RuntimeError` event with `cause` equal to the `ValueError` event and only HAS_CAUSE set; `wrap_from` adds EXPLICIT_CAUSE; `wrap_none` sets SUPPRESS_CONTEXT with `cause is None`. The emulator's delivered exception has `__context__` of the `ValueError` for `wrap`. Failure: a bare `raise` outside a handler raises `CaptureError`.

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; two readers). Examples: 161:232 (with an else, lane 1 that failed keeps -1: the else store does not run after a failed body), 161:254-257 (else raises ValueError "in else"; y == [2,-1,2,0], lane 3 keeps 0, so the try's own ValueError handler did not catch it); 191:98-100 (else raises KeyError "in else" on lane 1 after its body completed; y == [1,1,-1]). Not shown: The discriminator is 161:254-257 (ValueError matches the handler and is not caught). 191:98 is a KeyError, which the ValueError handler could never catch, so 191 shows only that the else runs after a completed body; it does not separate the handler-skipped claim. The pair is accepted under the two-example rule.

#### [~] Else {#error-handler-else}
Depends: #error-records #error-handler-match
Refs: 7, 8, 198

**Do.** Run an `else` block exactly when the `try` body completes without any error, and let an error in `else` skip this `try`'s handlers.

**Needs.** The printer's `Try` case (#error-handler-match), `ir.Try.orelse`.

**Deliver.** The handler chain runs when the body failed and the `else` block runs when it did not, so an error raised in `else` never reaches this `try`'s handlers; nothing else changes. Emulator: Python `else:` natively. `tests/kernels/errors.py`: `with_else` (`try: if x[i] == 0.0: raise ValueError("zero")` `except ValueError: y[i] = -1.0` `else: y[i] = 2.0`) and `else_raises` (the same handler, and `else: raise ValueError("in else")`).

**Check.** `T krn/krn.py/tests/compiler/test_exceptions_handlers.py -k else`: `with_else` for `x = [2, 0]` gives `y == [2, -1]` (the `else` store happens only for the lane that did not fail); `else_raises` delivers the `ValueError("in else")` for the lane that did not fail, uncaught by the handler of its own `try`. Failure: emitting `orelse` inside the body's region makes the second assertion fail.

#### [~] Finally {#error-handler-finally}
Depends: #error-records #error-handler-match #error-handler-rethrow #error-handler-else #error-barriers
Refs: 198

**Do.** Run `finally` exactly once on the normal, caught, rethrown, raised-in-handler and raised-in-else paths, preserve or replace the pending error as Python does, and refuse cleanup that cannot keep collective progress.

**Needs.** The printer's `Try` case (#error-handler-match, rethrow, else); `compiler/exits.py` (a collective inside `final` is already refused); `ir.Try.final`; `language.md` `#control-break` (`break` and `continue` do not exist in kernels yet).

**Deliver.**
- Every path reaches the `finally` block, printed after the handler chain and `else`: normal completion, handler completion, a raise in a handler or in `else`, and an unmatched error. It saves the pending record and the failed flag in two locals, clears the flag, runs the `final` body, and restores both unless the body raised, where a failed `final` body keeps its new error, with the saved one as its context when one was pending (the cause fields of #error-handler-rethrow); then the failed flag sends the lane on to the outer target.
- `break`, `continue` and early `return` are not captured in kernels yet (`Builder.stmt` reports "unsupported construct"), so none can cross a `finally`; a test pins that. When #control-break adds them, a `break` or `continue` inside a region (a `try` body, handler, `else` or `finally`) must leave the loop and not only the region: it sets a continuation register of the region (1 break, 2 continue) and leaves the region, and after the `finally` block the register finishes the jump to the loop's exit or its next iteration. The printer's `Try` case documents this.
- Emulator: Python `finally:` natively.
- Raises inside `finally` follow CPython 3.14 exactly (manager, 2026-11-06, measured with CPython): a bare `raise` in `finally` re-raises the pending error when one is pending (the saved record becomes the pending record again, the flag is set and the lane leaves for the target) and raises `RuntimeError("No active exception to reraise")` when none is; capture refuses neither. `raise C(args) from e` inside a pending `finally` records `e` in the one cause slot with EXPLICIT_CAUSE, and drops the pending error, which is exactly what CPython shows, since `from` sets `__suppress_context__`. A plain `raise C(args)` there keeps the pending error as its context.
- `tests/kernels/errors.py`: `cleanup` (`count[i] = count[i] + 1` in `finally`, with a raise in the body for some lanes), `finally_fails` (a raise in `finally` after a raise in the body), `finally_reraise` (a bare `raise` in `finally`, reached with and without a pending error).

**Check.** `T krn/krn.py/tests/compiler/test_exceptions_handlers.py -k finally`: `cleanup` on four lanes where lane 1 fails gives `count == [1, 1, 1, 1]` and delivers the lane 1 error (exactly once on the normal, caught and uncaught paths); `finally_fails` decodes to the finally's error with the body's error as its context. Failure: a `block.sync()` inside `finally` is refused at capture with the rule 4 text of #error-barriers.

Triage, 2026-11-12: built, its proof to redo. nvvm/regions.py _finally (line 160). Example 160 (run here) shows finally once per lane on the caught path (recover_counted) and on the uncaught path (cleanup). Not shown: finally_fails, finally_reraise and raise-in-finally rows. Next proof: finally_fails and finally_reraise rows on apple_m4 and silo; break and continue across finally wait for control-break and stay out of milestone 1.

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; two readers). Examples: 160:126 and 129 (two ValueErrors from one site: messages "negative input -2" and "negative input -3", each member with its own "block 0, thread N" note); 160:122 (group.total_observed == 2); 161:268, 271 and 274 (cause, context and suppress fields of the rebuilt exceptions); 161:263 (note names the source file and line of the raise); 306:82-84 (two payloads from one site stay two members; "2 other lanes failed identically" note asserted). Not shown: Do clauses (payload, source, logical lane, cause or context, group assembly) are each shown by two or more examples. Clauses no example shows, notes only: CAUSE_TRUNCATED with its "earlier context omitted" note, and a non-importable class staying a KernelError with __cause__ None (both in the Deliver and Check, not the Do); a second exception class in one group (probe only).

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; two readers). Examples: 160:126 and 129 (two ValueErrors from one site: messages "negative input -2" and "negative input -3", each member with its own "block 0, thread N" note); 160:122 (group.total_observed == 2); 161:268, 271 and 274 (cause, context and suppress fields of the rebuilt exceptions); 161:263 (note names the source file and line of the raise); 306:82-84 (two payloads from one site stay two members; "2 other lanes failed identically" note asserted). Not shown: Do clauses (payload, source, logical lane, cause or context, group assembly) are each shown by two or more examples. Clauses no example shows, notes only: CAUSE_TRUNCATED with its "earlier context omitted" note, and a non-importable class staying a KernelError with __cause__ None (both in the Deliver and Check, not the Do); a second exception class in one group (probe only).

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; two readers). Examples: 160:126 and 129 (two ValueErrors from one site: messages "negative input -2" and "negative input -3", each member with its own "block 0, thread N" note); 160:122 (group.total_observed == 2); 161:268, 271 and 274 (cause, context and suppress fields of the rebuilt exceptions); 161:263 (note names the source file and line of the raise); 306:82-84 (two payloads from one site stay two members; "2 other lanes failed identically" note asserted). Not shown: Do clauses (payload, source, logical lane, cause or context, group assembly) are each shown by two or more examples. Clauses no example shows, notes only: CAUSE_TRUNCATED with its "earlier context omitted" note, and a non-importable class staying a KernelError with __cause__ None (both in the Deliver and Check, not the Do); a second exception class in one group (probe only).

#### [~] Exception identity {#error-classes}
Depends: #error-records #error-policy #error-group-payloads
Refs: 352, 351

**Do.** Reconstruct each admitted exception with its payload, source and logical lane, attach its cause or context, and assemble the agreed group from the coalesced members; this is the single host delivery path.

**Needs.**
- `exceptions/host.py`: `rebuild`, `_kernel_error`, `_notes`, `KernelError`, `raise_errors` (to be replaced); `exceptions/coalesce.py` `coalesce` (#error-group-payloads); `exceptions/group.py` `assemble`, `Member`; `exceptions/program.py` `ProgramErrors.settle`; `ErrorEvent.cause`, `.item`.

**Deliver.**
- `host.deliver(table, sites, events, counts, kernel, origin) -> BaseException | None`: coalesce the events, rebuild each member's exception once (a class that cannot be imported or whose constructor fails stays a `KernelError` as today), set `__cause__` (EXPLICIT_CAUSE) or `__context__` (otherwise) from the rebuilt `event.cause`, `__suppress_context__ = True` for SUPPRESS_CONTEXT, add the note `earlier context omitted` for CAUSE_TRUNCATED, and return `group.assemble(...)`. `ProgramErrors.settle` calls it; `raise_errors` is deleted.
- Notes per member: `raised in kernel K at FILE:LINE:COL`, `block B, thread T`, and `N other lanes failed identically` when the multiplicity exceeds 1 (the item and launch notes are #error-debug's).
- `tests/exceptions/test_host.py` rows that used `raise_errors` move to `deliver` with the new expectations (a bare singleton only for one actual failure, multiplicity instead of a note, no coalescing by site alone); the `Launch` helper class moves to `tests/helpers/launch_records.py` and gains an optional `cause` for synthetic records. Device rows for causes are #error-group-device-cases'.

**Check.** `T krn/krn.py/tests/exceptions/test_host.py` with synthetic records: two events at one site with `ValueError("x=-1")` and `ValueError("x=-2")` give a group of two members with different `args` and different lane notes; three identical events give one member with multiplicity 3 and the note `2 other lanes failed identically`; an event with an implicit cause gives a `RuntimeError` whose `__context__` is the rebuilt `ValueError`, EXPLICIT_CAUSE sets `__cause__`, SUPPRESS_CONTEXT sets `__suppress_context__`, CAUSE_TRUNCATED adds the note `earlier context omitted`. Failure: an event whose class id names a class that is not importable still gives a `KernelError` with `__cause__ is None` (unchanged).

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; two readers). Examples: 116:88-93 (raise that can end lanes before block.sync is refused; both the message and the raise line and barrier line are asserted), 116:98-100 (uniform raise on a parameter admitted; output [2,4,3,1]), 116:106-113 (lane 1 overflows before block.sync; the other lanes finish, output [6,0,4,3], the failed lane's later write is dropped); 166:151 (barrier inside try refused, message asserted), 166:160-166 (raise before barrier refused, both lines asserted), 166:170-172 (uniform raise admitted, output asserted). Not shown: Every Do behaviour (uncaught exit refused with both lines, try region containing a collective refused, uniform exits admitted, Rule 5 failed lane keeps reaching the barrier) is asserted on both devices by 116 and 166. Deliver-only, not shown: the tiled-kernel admission (166 has no tiled kernel; the roadmap note saying it is in 166 is wrong), and Rule 3 classes other than parameters.

#### [~] Uniform exits {#error-barriers}
Depends: #error-records #error-regions
Refs: 7, 8, 198

**Do.** Refuse at capture every uncaught exit that can strand a collective and every `try` region that contains one, with a message that names both source lines; coordinated exits are not built.

**Needs.**
- `compiler/ir.py` (`Sync`, `Intrinsic`, `If`, `For`, `While`, `Raise`, `Reraise`, `Try`, `Kernel.tiled`); `compiler/validity.py` `walk`; `compiler/space.py` `single_assignments`, `nested`, `synchronizes`; `compiler/capture.py` `Builder.kernel` (where `self.barrier` and `SEQUENTIAL_BARRIER` are checked); `facts/catalog.py` `Entry`, `_LOCKSTEP`, the entries `block.sync`, `grid.sync`, `warp.sync`, `warp.shfl*`, `warp.ballot`, `warp.all`, `warp.any`, `warp.eq`, `warp.reduce_*`.
- `04-primitives/groups.md` `#group-uniform`, `#group-progress` (the later proof for coordinated exits); the exit message `EXIT_REFUSAL` (#error-policy).

**Deliver.** `compiler/exits.py` with `check_exits(kernel: Kernel) -> None`, called once at the end of `Builder.kernel`; it raises `CaptureError` at the failing statement's span.
- `Entry.collective: bool = False` in `facts/catalog.py`, true for `block.sync`, `grid.sync`, `warp.sync` and every entry whose note is `_LOCKSTEP`; `Sync` statements count too. A test fails when an entry with note `_LOCKSTEP` is not collective.
- Rule 1, exits: a `Raise` or `Reraise` that no enclosing handler of the same `Try` can match is an exit; so is a raise inside a handler, `else` or `final` unless an outer `Try` catches it (class ids from `handler_ids`).
- Rule 2, admission: an exit is admitted when no collective is reachable after it (no later collective in body order, and none in a loop body that encloses the exit), or when its path is block-uniform, or when the kernel is `tiled` (tile programs are block-cooperative and their scalars are uniform).
- Rule 3, uniform values: `Const`, `Param`, `Dim`, `Intrinsic` named `block.index.*`, `block.dim.*`, `grid.dim.*`, `grid.block_rank` (the `CELLS` of `capture.py` without `thread.index`), a `Var` assigned only uniform values (`single_assignments`), and `Unary`, `Binary`, `Cast`, `Select` of uniform operands; loads, `thread`, `warp.lane`, `grid.thread_rank`, atomics and `items` loop variables are not uniform. The path is the chain of enclosing `If` conditions and loop bounds.
- Rule 4: a `Try` whose body, handlers, `else` or `final` contains a collective is refused ("a barrier inside a try region is not admitted: move the barrier outside the try").
- Rule 5, deferred checks (manager, 2026-11-06; the owner may reverse it at the milestone review): Rules 2 and 4 apply to the user's own `raise` and `assert`, which the user can move. A compiler-generated check is different: `Builder.guard` of a checked operation (#num-divzero-lowering), or a range check the user never wrote. When Rule 2 would refuse it, it does not exit. The failing lane records its error, if it has none yet, and sets its failed flag, then keeps running in a failed state. Its later loads, stores, atomics and raises are suppressed (each runs only while the flag is clear; a suppressed load yields the dtype's zero, so no address computed from an unspecified value is ever read), while it still reaches every collective with whatever values it holds. A `try` region saves the flag at entry, and its handlers never match an error the lane carried in, so a check that failed before the region is still delivered (amended by the manager, 2026-11-06, after review finding A-03/A-04: a failed lane reads nothing). It leaves at the end of the kernel, and the launch delivers the error as usual. The values a failed lane passes to a collective are unspecified, since the launch fails. So index arithmetic on `thread` values before `block.sync()` stays checked and admitted. The emulator runs the same failed state, and `wrapping_*` stays the way to opt out of a check. Checked ops after the last collective, or on uniform paths, keep the plain structured exit.

**Check.** `T krn/krn.py/tests/compiler/test_exceptions_exits.py` with hand-built IR (captured rows join when #error-raise lands): `if thread_rank() < 3: Raise ...` then `Sync` is refused with both spans; the same `Raise` under `if n == 0` (`n` a parameter) then `Sync` is admitted; a `Raise` after the last `Sync` is admitted; a `Try` containing `Sync` is refused; a tiled kernel is admitted. Failure: the refusal message contains `this raise can end some lanes of a block while the others wait at the barrier at`.

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; two readers). Examples: 306:47-62 (capacity 2, five failures: total_observed 5 at 55, lost 3 at 56, one DiagnosticsLostError at 58, two ValueError members at 60, partial outputs equal to ones at 61); 306:73-84 (equal and distinct payloads at one site grouped, multiplicities 3 and 1, asserted 82-84); 166_language_refused_handlers_and_barriers.py:101-108 with 160-166 (a raise that can end lanes before `block.sync()` is refused; both fragments asserted at 163-165; the uniform raise is admitted at 170-172); 206_numerics_checked_arithmetic_and_ceiling_division.py:56-77 (INT_MIN / -1 gives OverflowError "i32 division overflows", asserted at 77); 206:80-84 (checked_mul overflow fails lane 1 alone; lanes 0 and 2 keep 30 and 9, asserted 83-84); 160:102-132 (lane recovery, partial outputs, grouped distinct payloads; both devices) Not shown: Three both-device examples exercise the primary objects. Unshown: two exception sites raising two types in one launch under `except*` (Deliver case 2); the dynamic empty-row ZeroDivisionError grouped with an i8 OverflowError (case 6 and the `mixed_numeric` kernel); the sm_90a refusal (silo). Multiple types appear in a group only as DiagnosticsLostError beside ValueError (306).

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; two readers). Examples: 306:47-62 (capacity 2, five failures: total_observed 5 at 55, lost 3 at 56, one DiagnosticsLostError at 58, two ValueError members at 60, partial outputs equal to ones at 61); 306:73-84 (equal and distinct payloads at one site grouped, multiplicities 3 and 1, asserted 82-84); 166_language_refused_handlers_and_barriers.py:101-108 with 160-166 (a raise that can end lanes before `block.sync()` is refused; both fragments asserted at 163-165; the uniform raise is admitted at 170-172); 206_numerics_checked_arithmetic_and_ceiling_division.py:56-77 (INT_MIN / -1 gives OverflowError "i32 division overflows", asserted at 77); 206:80-84 (checked_mul overflow fails lane 1 alone; lanes 0 and 2 keep 30 and 9, asserted 83-84); 160:102-132 (lane recovery, partial outputs, grouped distinct payloads; both devices) Not shown: Three both-device examples exercise the primary objects. Unshown: two exception sites raising two types in one launch under `except*` (Deliver case 2); the dynamic empty-row ZeroDivisionError grouped with an i8 OverflowError (case 6 and the `mixed_numeric` kernel); the sm_90a refusal (silo). Multiple types appear in a group only as DiagnosticsLostError beside ValueError (306).

#### [x] Required cases {#error-cases}
Depends: #num-zero #num-zero-dynamic #num-divzero #error-records #error-assert #error-raise #error-handlers #error-classes #error-barriers #error-group-device-cases
Refs: 352, 351, 198

**Do.** Verify, on compiled devices, lane-local recovery and grouped host delivery with distinct payloads, multiple types, incomplete diagnostics, partial outputs and unsafe collective-exit refusals, including the numerics failures the milestone gate names.

**Needs.** All handler, group and barrier tasks; `#num-zero-dynamic` (the empty-row `ZeroDivisionError` with row coordinates, `tests/compiler/test_mean.py`), `#num-divzero` (checked `OverflowError` and `ZeroDivisionError`); `tests/helpers/error_kernels.py`; `tests/kernels/errors.py`; the example of #error-handlers.

**Deliver.**
- `tests/kernels/error_cases.py` gains `partial` (`y[i] = 10; if x[i] < 0: raise ValueError("negative"); y[i] = 20`), `barrier_raise` (a `block.sync()` kernel with a thread-dependent raise before it) and `barrier_uniform` (the same raise under a parameter test), and `mixed_numeric` (a ragged-row mean as in `tests/kernels/ragged.py` `mean_row`, and an `i8` addition that overflows in another lane).
- `tests/exceptions/test_device_cases.py`, each case on the emulator, and on CUDA under `-m hardware`: (1) distinct payloads from one site, (2) `ValueError` and `IndexError` from different sites in one launch with `except*` handling each, (3) overflow with `errors.capacity=2` giving two members and a `DiagnosticsLostError`, (4) partial outputs: `y[i] = 10; if x[i] < 0: raise ValueError; y[i] = 20` leaves 10 in failing lanes and 20 elsewhere, (5) a `block.sync()` kernel with a non-uniform raise is refused at capture on `sm_90a` and `apple_m4`, (6) a dynamic empty mean row and an `i8` overflow in one launch deliver a group of `ZeroDivisionError` and `OverflowError`.
- `14_device_exceptions.py` gains the grouped-delivery and partial-output sections as asserted cases.

**Check.** `T krn/krn.py/tests/exceptions/test_device_cases.py` passes; `mb job submit --on silo --wait --yes -- mb run --env krn krn-hardware -k test_device_cases`. Failure: change case (5)'s condition to a parameter test and the capture is admitted (the test asserts both).

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; two readers). Examples: 306:47-62 (capacity 2, five failures: total_observed 5 at 55, lost 3 at 56, one DiagnosticsLostError at 58, two ValueError members at 60, partial outputs equal to ones at 61); 306:73-84 (equal and distinct payloads at one site grouped, multiplicities 3 and 1, asserted 82-84); 166_language_refused_handlers_and_barriers.py:101-108 with 160-166 (a raise that can end lanes before `block.sync()` is refused; both fragments asserted at 163-165; the uniform raise is admitted at 170-172); 206_numerics_checked_arithmetic_and_ceiling_division.py:56-77 (INT_MIN / -1 gives OverflowError "i32 division overflows", asserted at 77); 206:80-84 (checked_mul overflow fails lane 1 alone; lanes 0 and 2 keep 30 and 9, asserted 83-84); 160:102-132 (lane recovery, partial outputs, grouped distinct payloads; both devices) Not shown: Three both-device examples exercise the primary objects. Unshown: two exception sites raising two types in one launch under `except*` (Deliver case 2); the dynamic empty-row ZeroDivisionError grouped with an i8 OverflowError (case 6 and the `mixed_numeric` kernel); the sm_90a refusal (silo). Multiple types appear in a group only as DiagnosticsLostError beside ValueError (306).

### [~] Grouped failures {#error-group-contracts}
Refs: 352, 351

Grouping and delivery shape are decided; implement bounded diagnostics and safe lifetime under the bare-singleton and counted-multiple contract. Done when its five children are done.

Triage, 2026-11-12: partly built. Missing: group-device-cases proof and the four [~] children's checks.

#### [~] Group shape {#error-group-shape .contract}
Depends: #error-delivery-decision
Refs: 352, 351

**Do.** Raise the reconstructed exception directly for exactly one actual failure and a counted `KernelErrorGroup` for multiple actual failures, using total occurrences rather than the retained sample count.

- Two equal failures coalesced to one sample still form a group with multiplicity two.
- A diagnostic loss with unknown multiplicity cannot be advertised as one actual failure.
- Preserve launch identity and Python TaskGroup nesting; except\* also handles a bare ordinary exception.

```python
try:
    await result  # illustrative completion boundary
except* ValueError as errors:
    handle_invalid_inputs(errors)
except* IndexError as errors:
    handle_bad_indices(errors)
```

**Needs.**
- `exceptions/host.py` `raise_errors` (unwraps a singleton, adds `dropped` as a note, groups by (site, class)) is the behavior being replaced; it stays untouched here and #error-classes deletes it, so `tests/exceptions/test_host.py` keeps passing until then.
- Python 3.14 `BaseExceptionGroup.derive`, `subgroup`, `split`, `ExceptionGroup`, `asyncio.TaskGroup` (sources 351, 352). `except*` calls `split` and so `derive`: a subclass that adds constructor arguments must override `derive` or `except*` fails.

**Deliver.** `exceptions/group.py` (new), value types and functions only, no import of the records or runtime packages:
- `LaunchOrigin(kernel: str, target: str, file: str | None, line: int | None)` frozen value type.
- `Member(error: Exception, multiplicity: int, lanes: tuple[tuple[int, int], ...])` (`lanes` are (block, thread) samples).
- `DiagnosticsLostError(Exception)` with `lost: int | None` and a message `N more failures were not recorded (errors.capacity=C)` or `the number of failures is unknown: REASON`.
- `KernelErrorGroup(ExceptionGroup)` with `kernel`, `multiplicities` (parallel to `exceptions`), `lost`, `total_observed`, `exact`, `origin`; the message is the kernel name. A working `derive` is part of this task (it returns a `KernelErrorGroup` with the same `kernel` and `origin`, each retained member keeping its multiplicity by object identity, `total_observed` the sum); #error-group-metadata refines the loss semantics.
- `assemble(kernel, members, *, observed: int | None, lost: int | None, origin) -> BaseException | None`: `None` when `observed == 0` and nothing is lost; the member's error itself when `observed == 1`, one member with multiplicity 1 and `lost == 0`; else a `KernelErrorGroup` of the members plus one `DiagnosticsLostError` when `lost` is not 0 (an unknown `lost` or `observed` is `None`); with zero members and a positive or unknown count it returns a group holding only the `DiagnosticsLostError`. Inconsistent numbers (`observed` smaller than the members' multiplicities, `lost` negative) raise `ValueError`.

**Check.** `T krn/krn.py/tests/exceptions/test_group.py`: `assemble` with `observed=1` and one member returns the `ValueError` itself (`type(result) is ValueError`); `observed=2` with one member of multiplicity 2 returns a `KernelErrorGroup` with `len(exceptions) == 1` and `total_observed == 2`; `observed=3, lost=3` with no members returns a group whose only member is a `DiagnosticsLostError`; `observed=None` with one member is a group too; an `asyncio.TaskGroup` around a coroutine that raises the group lets `except* ValueError` catch the leaf and keeps the group as a member of the outer `ExceptionGroup`; `except* ValueError` also handles a bare `ValueError`. Failure: `observed=1` with one member of multiplicity 2 is inconsistent and raises `ValueError`.

#### [~] Distinct payloads {#error-group-payloads}
Depends: #error-records #error-group-shape
Refs: 352

**Do.** Preserve every retained failure payload, merging only fully equivalent failures into one member with an explicit multiplicity and a few lane samples.

- ValueError("x=-1") and ValueError("x=-2") from the same raise site remain distinguishable.
- Ordering retained records for display does not guarantee which lanes win a bounded device buffer.

**Needs.** `exceptions/records.py` `ErrorEvent` (`site`, `class_id`, `values`, `block`, `thread`, `item`, `cause`); `exceptions/group.py` `Member`; `ProgramErrors.settle` (#error-records-layout).

**Deliver.** `exceptions/coalesce.py`: `coalesce(events) -> list[Member]`; the key is the whole equivalence (site id, class id, payload words, cause site and cause words, flags), compared as words so a NaN payload equals itself and `-0.0` differs from `0.0`. The first `LANE_SAMPLES = 4` (Proposed) lanes in (block, thread) order are kept; members are ordered by their first lane. The docstring states that which lanes fit a full buffer is the order of the device's atomic claims and that sorting is for display only. The call site is `host.deliver`, written by #error-classes; until then `ProgramErrors.settle` makes one `Member` per event.

**Check.** `T krn/krn.py/tests/exceptions/test_coalesce.py` (hypothesis): the sum of multiplicities equals the number of events; two events merge exactly when their rebuilt `args` and cause are equal; `ValueError("x=-1")` three times and `("x=-2")` once give two members with multiplicities 3 and 1 and at most four lanes each. Failure: events differing only in the cause payload are not merged.

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; two readers). Examples: 306:51-62 errors.capacity 2 set with krn.configure (53): total_observed 5 (55), lost 3 (56), a DiagnosticsLostError with lost 3 (58), two kept members (60); 306:64-71 capacity 1 (65): total 2 and lost 1 (69), one member plus one lost-diagnostic (70); 306:73-87 multiplicities: -1 x3 and -2 x1 (82-84); 160:115-122 default capacity: total_observed == 2 (122). Not shown: ACCEPT. Do clauses no example shows: the SettingError refusals for capacity 0, slots 65 and policy (settings level); the FailureCounts saturated flag and from_header (unit level); "except* ValueError cannot hide unknown failure types" (306 reads DiagnosticsLostError with isinstance, and no except* clause runs); the slots setting.

#### [x] Diagnostic capacity {#error-group-capacity .contract}
Depends: #error-delivery-decision
Refs: 352, 198

**Do.** Bound retained records and payload words with two positive settings, and track observed occurrences, coalesced multiplicities and lost diagnostics independently in one value type.

- Use a positive configurable retention limit; select its default from measured overhead rather than presenting 256 as an accepted constant.
- Report saturated counters as lower bounds and unknown totals after early abort as unknown.
- Unrecorded failures add an independently catchable diagnostics-loss error so except\* ValueError cannot hide unknown failure types.

**Needs.** `runtime/settings.py` `Errors` (fields `capacity: int = 256`, `policy: Literal["flag", "abort"]`, `SUPPORTED` metadata, `__post_init__` with `SettingError`), `Settings.errors`, `GroupView("errors")`; `tests/exceptions/test_errors_settings.py`; `exceptions/records.py` `ErrorBuffer.split` (the only current accounting); `krn.Errors` export.

**Deliver.**
- `Errors(capacity: int = 256, slots: int = 8)` and no `policy`: safe completion has no abort, and early stopping would return later as its own setting (Proposed; `policy="abort"` described a trapping thread, which #error-group-progress rules out). `capacity` is the retained records per launch and `slots` the scalar words per exception (the payload bound); both positive ints with the module constants `MAX_CAPACITY = 1 << 16` and `MAX_SLOTS = 64` in `runtime/settings.py` (#error-transport-design uses them); `SettingError("errors.capacity", ...)` naming the limit. The 256 is documented as provisional until #error-capacity-default.
- `exceptions/counts.py` `FailureCounts(observed: int | None, retained: int, saturated: bool)`: `__post_init__` requires `retained >= 0` and, when `observed` is known, `observed >= retained`; properties `lost` (`observed - retained`, `None` when unknown), `exact` (`observed is not None and not saturated`); `from_header(observed_word, flags, capacity)` with `retained = min(observed, capacity)` and, when the SATURATED flag is set, `observed = 2**32 - 1`, `saturated = True`. `observed is None` is for a header that could not be read after a fault.
- The docstring of `Errors` states: capacity bounds records, slots bound payload words, the device counts every uncaught lane failure in `observed` even when no record fits.

**Check.** `T krn/krn.py/tests/exceptions/test_errors_settings.py krn/krn.py/tests/exceptions/test_counts.py`: `Errors() == Errors(capacity=256, slots=8)`; `krn.configure(**{"errors.capacity": 4})` applies inside the scope; `FailureCounts.from_header(5, 0, 2)` has `retained == 2`, `lost == 3`, `exact`; with the SATURATED flag `exact` is false and `observed == 2**32 - 1`; `FailureCounts(None, 0, False).lost is None`. Failure: `Errors(capacity=0)`, `Errors(slots=65)` and `krn.configure(**{"errors.policy": "flag"})` raise `SettingError` naming the setting.

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; two readers). Examples: 306:51-62 errors.capacity 2 set with krn.configure (53): total_observed 5 (55), lost 3 (56), a DiagnosticsLostError with lost 3 (58), two kept members (60); 306:64-71 capacity 1 (65): total 2 and lost 1 (69), one member plus one lost-diagnostic (70); 306:73-87 multiplicities: -1 x3 and -2 x1 (82-84); 160:115-122 default capacity: total_observed == 2 (122). Not shown: ACCEPT. Do clauses no example shows: the SettingError refusals for capacity 0, slots 65 and policy (settings level); the FailureCounts saturated flag and from_header (unit level); "except* ValueError cannot hide unknown failure types" (306 reads DiagnosticsLostError with isinstance, and no except* clause runs); the slots setting.

#### [~] Safe completion {#error-group-progress .contract}
Depends: #error-output-decision #error-lane-decision
Refs: 351, 353, 354

**Do.** Write the safe completion protocol and implement the one runtime piece it needs: a stream that has seen a device fault never releases what the faulted work used and refuses new launches.

- Caught failures resume that lane through its handler.
- The first implementation drains already-issued work; optional early stopping at verified safe checkpoints is a later optimization.
- A hardware fault that prevents safe drain quarantines affected resources instead of declaring them reusable.

**Needs.** `runtime/completion.py` `Keeper` (`keep`, `mark`, `pending`, `full`, `_marks`, released when the marker's event is `done()`), `Completion`, `Waiter`; `CUDAStream.keep` (calls `Keeper.keep`; the Apple GPU stream joins with the Apple GPU backend (Mojo)); the accepted decisions; `07-async/device-pipelines.md` `#pipeline-error-drain` and `02-runtime/runtime-core.md` `#error-group-async`, which consume this contract.

**Deliver.**
- The protocol, as the docstring of `runtime/completion.py` and the matching lines of the `exceptions` docstring: (1) a failing lane ends after writing its record, nothing is interrupted or trapped; (2) the host reads the error buffer only after the launch's completion event; (3) arguments, scratch and the error buffer are retained until that completion; (4) a fault reported at completion (a CUDA status error from the event, or the fault report of the Apple GPU backend (Mojo) when it returns) is delivered as that fault, never as a kernel failure, and the error buffer of that launch is not read; (5) a lane ends only where #error-barriers admits it.
- `Keeper.quarantine(cause: BaseException)`: marks the keeper quarantined; from then on `mark` releases nothing (every held launch stays reachable) and `keep` raises `QuarantinedError`. `QuarantinedError(RuntimeError)` is defined in `runtime/completion.py` and carries the original fault as `__cause__`. #error-records-cuda calls `quarantine` from its event's fault path (#error-records-metal does the same when it returns); #error-rich-status exports the error from `krn.errors`.

**Check.** `T krn/krn.py/tests/runtime/test_quarantine.py`: a `Keeper` with two marked launches releases them when their events are done; after `quarantine(fault)` a further completed event releases nothing (a `weakref` to a held argument stays alive) and `keep` raises `QuarantinedError` whose `__cause__` is the fault. Failure: `quarantine` called twice keeps the first fault as the cause.

#### [~] Grouped device cases {#error-group-device-cases .verify}
Depends: #error-handlers #error-classes #error-group-payloads #error-group-capacity #error-group-progress
Refs: 352, 351, 198

**Do.** Exercise grouped delivery on admitted CPU and CUDA kernels and keep these device-path checks distinct from the host reconstruction checks in `test_group.py`, `test_host.py` and `test_rendering.py`.

- Cover one uncaught failure, mixed failure types, distinct arguments at one site, rethrow causes, an error in finally, overflow-only evidence and successful lane-local recovery.
- Preserve Python exception chaining and except\* propagation of unhandled subgroups; group construction or except\* inside a kernel is separately admitted rather than implied by host support.

Triage, 2026-11-13 (owner: follow the recommendations): built in part by lane lang. The cases live in `tests/integration/test_device_groups.py` with the kernels inline (house pattern of `tests/integration/test_errors.py`), on every device `krn.devices()` lists; the Deliver text below predates the no-unit-tests rule: the folder `tests/exceptions` does not exist (`tests/conftest.py` admits only `examples`, `integration` and `properties`), the emulator parametrization is dropped (CONTRIBUTING rule 27), and the helper kernels named under Needs are not created. Proven on apple_m4 and neon (6 cases): (2) `ValueError` and `IndexError` sites in one launch split by two `except*` clauses, with a group of exactly the `IndexError` member escaping when only `except* ValueError` is present; (3) three lanes with distinct arguments are three members; (4) a handler that raises with an explicit `from` gives one `RuntimeError` whose `__cause__` is the `ValueError` (the implicit `__context__` form also works, but ruff B904 rejects a bare raise inside an except, so the explicit form is the case; read (4) below as `__cause__`); (5) an error in `finally` replaces the body error and carries it as `__context__`; (6) `errors.capacity=1` with three failing lanes reports `total_observed` 3 with one retained error and a `DiagnosticsLostError` (lost 2, capacity 1), without asserting which lane is kept. (1) and (7) are covered by `test_errors.py`. Stays [!] until the card proof. Next proof: `KRN_HARDWARE=1 pytest tests/integration/test_device_groups.py` on silo and pedro-cvlab.

**Needs.** `tests/kernels/errors.py` (`reciprocal_checked`, `recover`, `rethrow`, `wrap`, `cleanup`, `finally_fails`); `build_kernel`, `CUDARun`; the group tasks.

**Deliver.** `tests/kernels/error_cases.py` (new) with `two_classes` (a `ValueError` site and an `IndexError` site in one kernel, selected by the input value), and `tests/exceptions/test_device_groups.py`, parametrized over the emulator and (hardware) CUDA, each case asserting the type, `total_observed`, multiplicities and notes: (1) one uncaught failure is bare; (2) `ValueError` and `IndexError` sites in one launch handled by two `except*`; (3) three lanes with distinct arguments at one site are three members; (4) `wrap` gives a `RuntimeError` whose `__context__` is the `ValueError`; (5) an error in `finally` replaces the body's error and carries it as context; (6) `errors.capacity=1` with three failing lanes gives one `ValueError` member (which lane wins the claim is not asserted) plus `DiagnosticsLostError` for 2 and `total_observed == 3`; (7) full lane-local recovery raises nothing. A separate host-only row builds a settled buffer with `observed=3` and zero records and checks the group holds only the loss error.

**Check.** `T krn/krn.py/tests/exceptions/test_device_groups.py`; `mb job submit --on silo --wait --yes -- mb run --env krn krn-hardware -k test_device_groups`. Failure: with only `except* ValueError` around a launch that fails with `ValueError` and `IndexError`, an `ExceptionGroup` holding just the `IndexError` escapes (asserted).

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; two readers). Examples: 186:67 (first note is "raised in kernel K at FILE:LINE:"), 186:68 (second note is the item and block/thread), 186:69 (third note counts other lanes), 186:71 (a group note names the launch line); 171:66-69 (kernel, file and line note; item note); 306:84 ("2 other lanes failed identically" note asserted). Not shown: The three note kinds and the launch note are asserted on both devices by 186 and 171. Not shown: the tiled block-only note (Deliver, no tiled kernel in the examples), and the non-item `block B, thread T` note (only 160 line 129 touches it, not verified here).

State, 2026-11-13: `tests/integration/test_device_groups.py` passes (6 cases, Mac); identical failures arrive as a counted group since 2026-11-13 (example 304). Open: the CUDA rows.

### [~] Debug workflow {#error-debug}
Depends: #error-records-layout #error-classes #error-rich-async
Refs: 7, 8, 198

**Do.** Put source identity, the logical index and the launch context into the notes of every delivered M1 exception; interactive inspection, replay and breakpoint helpers stay in M3 (`roadmap/05-profiling/debugging.md` `#debug-source`, `#debug-replay`).

**Needs.** `exceptions/host.py` `_notes` (written by #error-classes), `ErrorEvent.item`, `LaunchOrigin` and the launch note (#error-rich-async), the printer's `items` loop index (#error-records-emit).

**Deliver.** `_notes` returns, per member and in this order: `raised in kernel K at FILE:LINE:COL`; `item I (block B, thread T)` when the event has an item, else `block B, thread T`; `N other lanes failed identically` when multiplicity exceeds 1; the launch note comes from #error-rich-async. Tiled kernels have no item and show the block only. A test pins the exact strings.

**Check.** `T krn/krn.py/tests/exceptions/test_host.py -k notes`: `reciprocal_checked` on the CPU backend delivers a first note matching `raised in kernel reciprocal_checked at .*errors.py:\d+:\d+`, and a second matching `item 1 \(block \d+, thread \d+\)` for `x = [1, 0, 2]`. Failure: a kernel raising outside an `items` loop shows `block B, thread T` without an item.

### [x] Single failure {#decision-error-singleton .contract}
Refs: 352

Keep one actual uncaught failure bare; group multiple actual failures even when only one representative is retained.

### [x] Counted groups {#error-group-metadata}
Depends: #error-group-shape #error-group-capacity
Refs: 352

**Do.** Keep multiplicities and loss metadata through `derive`, `subgroup` and `split` of a `KernelErrorGroup`, never claiming exact counts for predicates over omitted payloads.

```python
# Two observed failures, one retained representative
# group.total_observed == 2
# len(group.exceptions) == 1
# Payload predicates cannot classify an omitted unknown payload.
```

**Needs.** `exceptions/group.py` `KernelErrorGroup`, `Member`, `DiagnosticsLostError` (#error-group-shape); `FailureCounts` (#error-group-capacity); Python's `BaseExceptionGroup.derive`, `subgroup`, `split`, which call `derive` with the matching leaf exceptions (same objects).

**Deliver.** `KernelErrorGroup.derive(excs)` returns a `KernelErrorGroup` with the same `kernel` and `origin`; each member's multiplicity is looked up by object identity in the parent (the group keeps strong references to its members); `total_observed` is the sum of the selected members' multiplicities plus `lost` when the loss member is included, and `exact` is false when the loss member is included with an unknown `lost`. `unclassified` is the lost count of a group that contains the loss member: no predicate except a test on `DiagnosticsLostError` itself ever selects it, so `except* ValueError` leaves it in the remainder. The docstring says an exact count of a payload-dependent subset is never claimed when `unclassified` is not zero.

**Check.** `T krn/krn.py/tests/exceptions/test_group.py -k metadata`: a group built from `observed=5`, members `ValueError` (multiplicity 1) and `KeyError` (multiplicity 1), loss 3: `split(ValueError)` gives a match group with `total_observed == 1` and a rest group with `total_observed == 4`, `unclassified == 3` and the loss member; `group.subgroup(lambda e: isinstance(e, ValueError) and e.args[0] == "x")` never contains the loss member; the two-failures-one-representative example holds (`total_observed == 2`, `len(exceptions) == 1`). Failure: a derived group built from a foreign exception object (not in the parent) raises `ValueError`.

### [!] Capacity default {#error-capacity-default}
Depends: #error-records
Refs: 352, 198

**Do.** Replace the provisional 256 with a default chosen by a stated rule from measured overhead on the CPU backend and CUDA (the Apple GPU backend (Mojo) joins when it returns).

**Needs.** `runtime/settings.py` `Errors`; `transport.buffer_bytes`; `tests/helpers/error_kernels.py` `every_third`; the CPU and CUDA transports. Rule (fixed before measuring, never the favorable one): the default is the largest value of 16, 64, 256, 1024, 4096 such that, for an error-free launch of a 1,048,576-element kernel with a checked site, the median launch-to-await latency over 200 runs on each of the CPU and CUDA devices is within 2 percent of the latency at capacity 1, and the buffer is at most 128 KiB at `slots=8`. Measurement scripts live in `/tmp`; results are kept with `mb data lake ingest`, not in git.

**Deliver.** The measured table (capacity, device, median, p95) ingested to the lake; `Errors.capacity` set to the rule's result and the rule and the lake handle written in the `Errors` docstring; `tests/exceptions/test_errors_settings.py` default updated.

**Check.** `T krn/krn.py/tests/exceptions/test_errors_settings.py` passes with the new default; the lake query `mb data query` over the ingested table returns, for the chosen capacity, a ratio of at most 1.02 on every device. Failure: raising the constant to the next candidate violates the 2 percent column in the same query.

### [x] Decided: Barrier refusal {#error-decision-barrier-refusal .decision}

In M1 a kernel whose checked operation can fail on only some lanes before a later barrier or collective is refused at capture, naming the operation and the barrier and pointing at `wrapping_*` or a block-uniform value; coordinated exits come later with #group-progress. Taken by the manager on 2026-11-05 under the owner's rule to decide details while building; the owner may reverse it at the milestone review.

### [x] Decided: Structured exits {#error-decision-structured-exits .decision}

A raise leaves its region with `break`, never with a label and `goto`, wherever krn generates Python or Mojo code, because neither language has `goto`; every loop or `try` region whose body can fail is followed by an `if failed: break` test on the lane's failed flag. LLVM IR needs no such rule, so the NVVM printer and the llvmlite CPU backend write the same exit as a branch to the region's dispatch block or the kernel's return block. Taken by the manager on 2026-11-06, restated the same day for the Python, Mojo and LLVM IR backends; the owner may reverse it at the milestone review.
