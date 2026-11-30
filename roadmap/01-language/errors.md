## [~] krn.errors — Source locations and Rich {#errors}
Gate: Numerical error cases agreed; transport precedes exception syntax.
Files: src/krn/exceptions/group.py (new), src/krn/exceptions/counts.py (new), src/krn/exceptions/transport.py (new), src/krn/exceptions/program.py (new), src/krn/exceptions/coalesce.py (new), src/krn/exceptions/host.py, src/krn/exceptions/records.py, src/krn/exceptions/schemas.py, src/krn/exceptions/device_safe.py, src/krn/exceptions/__init__.py, src/krn/_internals/records/envelope.py, src/krn/compiler/exits.py (new), src/krn/compiler/ir.py, src/krn/compiler/capture.py, src/krn/compiler/emit.py, src/krn/_internals/nvvm/ (failure.py, record.py, regions.py), src/krn/facts/catalog.py, src/krn/emulator/emulate.py, src/krn/runtime/settings.py, src/krn/runtime/completion.py, src/krn/runtime/cpu.py, src/krn/runtime/runtime.py, src/krn/backends/cuda_python.py, src/krn/profile/profiler.py, src/krn/errors.py, tests/exceptions/ (test_group.py, test_counts.py, test_transport.py, test_program.py, test_coalesce.py, test_launch_origin.py, test_rendering.py, test_device_cpu.py, test_device_cuda.py, test_device_groups.py, test_device_cases.py, test_guide_status.py, all new; test_host.py, test_records.py, test_device_safe.py, test_errors_settings.py), tests/compiler/ (test_exceptions_ir.py, test_exceptions_emit.py, test_exceptions_emulator.py, test_exceptions_capture.py, test_exceptions_exits.py, test_exceptions_assert.py, test_exceptions_handlers.py, all new), tests/runtime/test_quarantine.py (new), tests/log/test_record.py, tests/kernels/errors.py (new), tests/kernels/asserts.py (new), tests/kernels/error_cases.py (new), tests/helpers/error_kernels.py (new), tests/helpers/launch_records.py (new), tests/helpers/devices.py, tests/examples/test_examples.py, examples/planned/contracts/diagnostics/13_rich_errors.py (new), examples/working/contracts/language/14_device_exceptions.py (new), examples/working/primitives/diagnostics/04_print_assert_bounds.ipynb, README.md, CHANGELOG.md, ../krn.dev/src/content/docs/language/errors.md, ../krn.dev/data/spec/ (regenerated)

### [~] Rich-compatible exceptions {#error-rich}

#### [x] Show real failures {#error-rich-examples}

#### [x] Retain launch origin {#error-rich-async}
Depends: #error-records

#### [~] Separate built from planned {#error-rich-status}
Depends: #error-cases #error-group-device-cases #error-debug

#### [~] Check meaningful rendering {#error-rich-checks}
Depends: #error-records #error-classes

### [~] Bounded transport {#error-records}
Depends: #error-transport-design

#### [x] Record layout {#error-records-layout}
Depends: #error-transport-design

#### [x] Failure statement in the IR {#error-records-ir}
Depends: #error-records-layout

#### [~] Device writer {#error-records-emit}
Depends: #error-records-ir

#### [-] Emulator parity {#error-records-emulator}
Depends: #error-records-ir

#### [~] CPU transport {#error-records-cpu}
Depends: #error-records-emit

#### [~] Apple GPU transport {#error-records-metal}

DEFERRED (owner, 2026-11-06): returns with the Apple GPU backend (Mojo)
Depends: #error-records-emit

#### [~] CUDA transport {#error-records-cuda}
Depends: #error-records-emit #tooling-hosts

### [x] Failure reporting {#error-delivery-decision .decision}

### [x] Failed outputs {#error-output-decision .decision}

### [x] Initial exceptions {#error-admission-decision .decision}

### [x] Handler participants {#error-lane-decision .decision}

### [x] Failure contract {#error-policy .contract}
Depends: #error-delivery-decision #error-output-decision #error-admission-decision #error-lane-decision #error-group-shape #error-group-capacity #error-group-progress

### [~] Transport design {#error-transport-design .contract}
Depends: #error-policy

### [~] Capture exceptions {#error-capture}

#### [x] Checked assertions {#error-assert}
Depends: #error-records #error-policy #error-barriers #error-raise

#### [~] Checked raises {#error-raise}
Depends: #error-records #error-policy #error-barriers

#### [~] Exception regions {#error-regions}
Depends: #error-records #error-policy

#### [x] Exception handlers {#error-handlers}
Depends: #error-records #error-handler-match #error-handler-rethrow #error-handler-else #error-handler-finally

#### [x] Handler matching {#error-handler-match}
Depends: #error-records #error-raise #error-regions #error-barriers

#### [~] Rethrow {#error-handler-rethrow}
Depends: #error-records #error-handler-match

#### [~] Else {#error-handler-else}
Depends: #error-records #error-handler-match

#### [~] Finally {#error-handler-finally}
Depends: #error-records #error-handler-match #error-handler-rethrow #error-handler-else #error-barriers

#### [~] Exception identity {#error-classes}
Depends: #error-records #error-policy #error-group-payloads

#### [~] Uniform exits {#error-barriers}
Depends: #error-records #error-regions

#### [x] Required cases {#error-cases}
Depends: #num-zero #num-zero-dynamic #num-divzero #error-records #error-assert #error-raise #error-handlers #error-classes #error-barriers #error-group-device-cases

### [~] Grouped failures {#error-group-contracts}

#### [~] Group shape {#error-group-shape .contract}
Depends: #error-delivery-decision

#### [~] Distinct payloads {#error-group-payloads}
Depends: #error-records #error-group-shape

#### [x] Diagnostic capacity {#error-group-capacity .contract}
Depends: #error-delivery-decision

#### [~] Safe completion {#error-group-progress .contract}
Depends: #error-output-decision #error-lane-decision

#### [~] Grouped device cases {#error-group-device-cases .verify}
Depends: #error-handlers #error-classes #error-group-payloads #error-group-capacity #error-group-progress

### [~] Debug workflow {#error-debug}
Depends: #error-records-layout #error-classes #error-rich-async

### [x] Single failure {#decision-error-singleton .contract}

### [x] Counted groups {#error-group-metadata}
Depends: #error-group-shape #error-group-capacity

### [!] Capacity default {#error-capacity-default}
Depends: #error-records

### [x] Decided: Barrier refusal {#error-decision-barrier-refusal .decision}

In M1 a kernel whose checked operation can fail on only some lanes before a later barrier or collective is refused at capture, naming the operation and the barrier and pointing at `wrapping_*` or a block-uniform value; coordinated exits come later with #group-progress. Taken by the manager on 2026-11-05 under the owner's rule to decide details while building; the owner may reverse it at the milestone review.

### [x] Decided: Structured exits {#error-decision-structured-exits .decision}

A raise leaves its region with `break`, never with a label and `goto`, wherever krn generates Python or Mojo code, because neither language has `goto`; every loop or `try` region whose body can fail is followed by an `if failed: break` test on the lane's failed flag. LLVM IR needs no such rule, so the NVVM printer and the llvmlite CPU backend write the same exit as a branch to the region's dispatch block or the kernel's return block. Taken by the manager on 2026-11-06, restated the same day for the Python, Mojo and LLVM IR backends; the owner may reverse it at the milestone review.
