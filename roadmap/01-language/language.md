## [~] krn.types — Language and module boundaries {#language}
Gate: Numerical contract agreed; changes stay before release where possible.
Files: src/krn/__init__.py, src/krn/debug.py (new, moved from compiler/debug.py), src/krn/errors.py, src/krn/types/ (new package: __init__.py, numbers/__init__.py, numbers/scalar.py, numbers/integer.py, numbers/floating.py, string.py, tensor.py), src/krn/math/__init__.py, src/krn/memory.py (new), src/krn/groups/ (moved from frontend/groups/), src/krn/atomics.py (moved from frontend/atomic.py), src/krn/asyncio/__init__.py (new), src/krn/runtime/__init__.py, src/krn/runtime/validate.py (new), src/krn/runtime/runtime.py, src/krn/backends/cuda_python.py, src/krn/linalg/ (new package: __init__.py, sparse.py, sparse_build.py), src/krn/quantization.py (new), src/krn/_internals/__init__.py, src/krn/_internals/unicode_tables.py (moved), src/krn/compiler/capture.py, src/krn/compiler/exits.py (new), src/krn/compiler/source.py, src/krn/_internals/nvvm/ (the NVVM printer), src/krn/compiler/ir.py, src/krn/emulator/emulate.py, src/krn/frontend/kernel.py, src/krn/frontend/memory.py, src/krn/frontend/numerics.py (split into types/), src/krn/frontend/tile.py, src/krn/frontend/tensor.py, src/krn/_internals/public_api.py (new), tests/public_api.json (new), tests/test_public_surface.py, tests/test_project_scope.py (new), tests/test_standard_modules.py (new), tests/kernels/control.py (new), tests/kernels/values.py (new), tests/frontend/test_control_flow.py (new), tests/frontend/test_values.py (new), tests/frontend/test_constants.py (new), tests/frontend/test_number_protocols.py (new), tests/frontend/test_framework_cases.py (new), tests/frontend/test_annotations.py (new), tests/frontend/test_array_meaning.py (new), tests/frontend/test_exports.py (new), tests/frontend/test_floating.py (new), tests/frontend/test_index_failures.py (new), tests/compiler/test_escape.py (new), tests/test_exports_honesty.py (new), tests/typing/ (new), src/krn/_internals/escape.py (new), tests/runtime/test_launch_validation.py (new), tests/helpers/units.py, pyproject.toml, README.md, CHANGELOG.md, examples/ (07_python_in_kernels.py, 08_helper_functions.py and the files that import moved names)

### [~] Agree on module ownership {#module-tree .contract}

#### [~] krn.types {#module-types}

##### [x] numbers.integer {#module-integer}
Depends: #api-export-list #num-divzero-capture

##### [x] numbers.floating {#module-floating}
Depends: #module-integer

##### [~] string {#module-string}
Depends: #module-integer

##### [-] tensor {#module-tensor}
Depends: #module-floating #module-string

#### [~] krn.math and krn.fast.math {#module-math}
Depends: #module-tensor

#### [~] krn.memory krn.groups krn.atomics {#module-execution}
Depends: #module-math

#### [x] krn.runtime {#module-runtime}
Depends: #module-execution

#### [~] krn.la krn.quantization krn.unicode {#module-libraries}
Depends: #module-runtime #num-native-partials

##### [x] Linear algebra home {#lang-linalg-home}
Depends: #module-runtime #num-native-partials

##### [x] Block formats home {#lang-quantization-home}
Depends: #lang-linalg-home

##### [!] Reserved modules {#lang-reserved-modules}
Depends: #lang-quantization-home

#### [~] Retrieval and serving {#module-extensions}
Depends: #lang-reserved-modules

#### [~] krn._internals {#module-internals}
Depends: #api-exports

#### [~] Move private packages {#lang-internals-move}
Depends: #api-client-check

### [~] Remove failing exports {#api-exports}
Depends: #api-dlpack-honesty #config-flat

### [~] Set module boundaries {#api-modules}

#### [x] Public debug module {#lang-debug-module}
Depends: #module-extensions

#### [~] Summaries and examples {#lang-module-summaries}
Depends: #lang-debug-module

### [~] Unify array meaning {#api-arrays}

#### [~] Array contract {#lang-array-contract}
Depends: #module-tensor

#### [~] Shape checking {#api-shapes}
Depends: #lang-array-contract

#### [~] View cases {#api-views}
Depends: #lang-array-contract #num-layout-scope

#### [~] Data launchers {#api-launchers}
Depends: #api-views

#### [~] Logical storage types {#api-packed}
Depends: #layout-packed-contract #layout-packed-writes #layout-packed-admission #module-floating #api-views

### [~] Complete useful Python gradually {#api-vocabulary}

#### [~] Control flow {#api-control}

##### [~] Loop conditions {#control-condition}
Depends: #tooling-hosts

##### [x] Loop exits {#control-break}
Depends: #control-condition

##### [x] Loop else {#control-loop-else}
Depends: #control-break

##### [x] Short circuits {#control-shortcircuit}
Depends: #control-loop-else

##### [x] Pattern matching {#control-match}
Depends: #control-shortcircuit

##### [x] Runtime match {#lang-match-runtime}
Depends: #control-match

#### [x] Values and helpers {#api-values}

##### [~] Result syntax {#lang-return-capture}
Depends: #control-condition

##### [x] Local functions {#lang-closures}
Depends: #lang-return-capture

##### [~] Views and allocation refusals {#lang-values-refusals}
Depends: #lang-closures

#### [~] Constants and mutation {#api-constants}

##### [x] Infinity and NaN constants {#lang-const-inf}
Depends: #num-divzero-wrapping #tooling-hosts #lang-values-refusals

##### [~] Struct configuration {#lang-const-struct}
Depends: #lang-const-inf

#### [~] Number protocols {#api-numbers}
Depends: #module-floating #lang-const-struct

#### [ ] Escape hatch {#api-escape}
Depends: #api-exports

#### [~] Framework contract audit {#api-framework-audit .research}

##### [x] Literal conversion {#api-literal-decision .decision}

##### [~] Scalar promotion {#api-promotion-cases .contract}
Depends: #api-literal-decision #num-divzero-capture

##### [x] Broadcast boundaries {#api-broadcast-cases .contract}
Depends: #api-promotion-cases

##### [x] Capture effects {#api-capture-effects .contract}
Depends: #lang-const-inf

##### [~] Index failures {#api-index-failures .contract}
Depends: #api-capture-effects

#### [~] Vocabulary example {#lang-vocabulary-example}
Depends: #lang-match-runtime #lang-closures #lang-values-refusals #lang-const-struct #lang-debug-module

### [~] Project scope {#language-constraints}
Depends: #module-extensions

### [x] Deferred annotations {#api-annotations}

#### [~] Host launch path {#lang-annotations-host}
Depends: #num-layout-scope #api-exports

#### [~] Capture-side names {#lang-annotations-capture}

### [ ] Kernels across notebook cells {#lang-notebook-names}
Depends: #lang-annotations-capture

### [~] Standard modules {#module-standard}
Depends: #control-loop-else #api-capture-effects

### [~] Public exports {#api-private-manifest .contract}

#### [~] Public definitions {#lang-public-definitions}
Depends: #module-internals

#### [~] Export manifest {#api-export-list .contract}
Depends: #module-internals #lang-public-definitions #api-exports

#### [~] External clients {#api-client-check .verify}
Depends: #api-export-list #lang-module-summaries #lang-debug-module

#### [~] Incomplete exports {#api-stub-honesty .verify}

#### [~] DLPack placeholder {#api-dlpack-honesty}
Depends: #api-stub-honesty

### [x] Decided: Root namespace {#lang-decision-root-namespace .decision}

The root `krn` namespace keeps only the kernel core (kernel, struct, Const, AUTO, items, sum, Kernel, geometry types, Vector, Matrix, Tensor, T); everything else moves to its module (`from krn.groups import warp`, `from krn.atomics import atomic`, `from krn.memory import zeros`) with no aliases. Taken by the manager on 2026-11-05 under the owner's rule to decide details while building; the owner may reverse it at the milestone review.

### [x] Decided: Overlap {#lang-decision-overlap .decision}

A launch in which a written argument overlaps another argument is rejected with a TypeError naming both; a read-only buffer is rejected for a written argument. Taken by the manager on 2026-11-05 under the owner's rule to decide details while building; the owner may reverse it at the milestone review.
