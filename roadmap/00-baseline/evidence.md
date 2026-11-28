## [~] Evidence {#evidence}
Gate: Every support, coverage and example claim names what ran, on which device and software, against which independent oracle; compile, emulator, CPU and device results are never merged into one green cell, and every example can fail.
Files: `src/krn/_internals/compat/` (model.py, measured.py, analyze.py, new receipt.py, requirement.py), the maintenance modules (`tests/_internals/compat/matrix.py`, `src/krn/_internals/spec/build.py`, `src/krn/_internals/compat/docstrings.py`, `src/krn/_internals/compat/tree_digest.py`, `src/krn/_internals/coverage/report.py`, `src/krn/_internals/conformance/build.py`, `src/krn/_internals/receipts/export.py`, docs_cases.py, docs_claims.py, receipt.schema.json), `tests/conftest.py`, `tests/**/test_*.py` that name `avx512` (47 files, #test-mark-isa), one-line `receipt` marks in `tests/compiler/test_mean.py`, `test_numerics.py`, `test_narrow.py`, `tests/emulator/test_narrow.py`, `tests/frontend/test_groups.py`, `tests/hw/test_devices.py`, `test_system.py`, `test_native.py`, `tests/profile/test_native.py`, `test_hardware.py` (#quality-reconcile), `tests/helpers/` (new marks.py; example_launch.py), `tests/marks/` (new), `tests/lanes/` (new), `tests/_internals/compat/` (plugin.py, test_*.py, new test_receipt.py), `tests/spec/` (test_spec.py; new test_tree_digest.py, test_coverage_report.py, test_conformance.py, test_export_receipts.py, test_docs_cases.py, test_docs_claims.py), `tests/examples/` (new contract.py, test_contract.py, test_levels.py; test_examples.py), `tests/docs/` (new), `pyproject.toml`, root `mb.toml` (the `krn-compat` and `krn-coverage` tasks and the lane tasks, all in `[envs.krn.tasks]`), `examples/README.md`, the 16 example files named in #example-assert-set, and in `../krn.dev` `data/conformance.json`, `data/compat/matrix.json` and `src/content/docs/results/conformance.mdx`

### [~] Separate status dimensions {#quality-status .contract}
Depends: #tooling-green-suite
Refs: 7, 8

### [~] Scope each cell {#quality-scope}
Depends: #quality-status #test-mark-contract
Refs: 7, 8

### [~] Make coverage honest {#quality-coverage}
Refs: 7, 8, 252

#### [~] Coverage report {#quality-coverage-report}
Depends: #test-mark-contract #quality-status
Refs: 252

#### [~] Conformance totals {#quality-coverage-conformance}
Refs: 252

### [!] Reconcile existing reports {#quality-reconcile}
Depends: #quality-export #test-mark-isa #tooling-hosts
Refs: 7, 8

### [x] Export evidence {#quality-export}
Depends: #quality-scope
Refs: 7, 8

#### [~] Receipt schema {#quality-export-schema}
Depends: #quality-scope
Refs: 7, 8

#### [~] Publish receipts {#quality-export-publish}
Depends: #quality-export-schema
Refs: 7, 8

### [~] Capability-based marks {#test-requirements}
Refs: 67, 15

#### [~] Define categories {#test-mark-contract .contract}
Depends: #tooling-green-suite
Refs: 67, 15, 205

#### [~] Resolve eligibility {#test-mark-admission}
Depends: #test-mark-contract
Refs: 67, 15, 205

#### [-] Remove accidental x86 assumptions {#test-mark-isa}
Depends: #test-mark-admission
Refs: 67, 15, 205

#### [-] Assign lanes {#test-mark-lanes}
Depends: #test-mark-admission #test-mark-isa #quality-export-publish #quality-coverage-report #tooling-hosts
Refs: 67, 15

### [-] Executable documentation {#test-docs}
Refs: 93, 94

#### [-] Case identity {#docs-case-id}
Depends: #quality-export-schema #test-mark-contract
Refs: 93, 94

#### [-] Collector trial {#docs-collector}
Depends: #test-mark-contract #test-mark-admission #quality-coverage-report #docs-case-id
Refs: 93, 94

#### [-] Claim validation {#docs-claims}
Depends: #quality-export #docs-collector
Refs: 93, 94

### [x] Public surface and data {#done-docs}
Refs: 7, 8, 253

### [x] Example acceptance contract {#example-case-contract .contract}
Depends: #tooling-green-suite #tooling-example-folders
Refs: 7, 8, 253

### [~] Label the observed level {#example-label-harness}
Depends: #example-case-contract #quality-status #test-mark-admission #test-mark-isa #tooling-example-folders
Refs: 253

### [x] Give the unasserted examples real assertions {#example-assert-set}
Depends: #example-case-contract #tooling-example-folders
Refs: 253

#### [~] Settings and compile flags {#example-assert-settings}
Depends: #example-case-contract #tooling-example-folders
Refs: 253

#### [x] Refusals and captured source {#example-assert-capture}
Depends: #example-case-contract #tooling-example-folders
Refs: 253

#### [~] Catalog and selectors {#example-assert-tables}
Depends: #example-case-contract #tooling-example-folders
Refs: 253

#### [~] Variants and ladders {#example-assert-families}
Depends: #example-case-contract #tooling-example-folders
Refs: 253

#### [-] Emulator barriers and bounds {#example-assert-emulator}
Depends: #example-case-contract #tooling-example-folders
Refs: 253

#### [-] Breakpoints {#example-assert-breakpoints}
Depends: #example-case-contract #tooling-example-folders
Refs: 253

#### [~] CPU atomics and streams {#example-assert-cpu}
Depends: #example-case-contract #tooling-example-folders
Refs: 253

#### [~] Close the debt {#example-assert-close}
Depends: #example-assert-settings #example-assert-capture #example-assert-tables #example-assert-families #example-assert-emulator #example-assert-breakpoints #example-assert-cpu
Refs: 253

### [x] Decided: Rate {#quality-decision-rate .decision}

Public pass rate = pass ÷ (pass + partial + fail), with skipped subjects in their own column. Taken by the manager on 2026-11-05 under the owner's rule to decide details while building; the owner may reverse it at the milestone review.

### [x] Decided: Unverified {#quality-decision-unverified .decision}

Result rows that cannot be verified leave the public page until a fresh run. Taken by the manager on 2026-11-05 under the owner's rule to decide details while building; the owner may reverse it at the milestone review.
