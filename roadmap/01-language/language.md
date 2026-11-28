## [~] krn.types — Language and module boundaries {#language}
Gate: Numerical contract agreed; changes stay before release where possible.
Files: src/krn/__init__.py, src/krn/debug.py (new, moved from compiler/debug.py), src/krn/errors.py, src/krn/types/ (new package: __init__.py, numbers/__init__.py, numbers/scalar.py, numbers/integer.py, numbers/floating.py, string.py, tensor.py), src/krn/math/__init__.py, src/krn/memory.py (new), src/krn/groups/ (moved from frontend/groups/), src/krn/atomics.py (moved from frontend/atomic.py), src/krn/asyncio/__init__.py (new), src/krn/runtime/__init__.py, src/krn/runtime/validate.py (new), src/krn/runtime/runtime.py, src/krn/backends/cuda_python.py, src/krn/linalg/ (new package: __init__.py, sparse.py, sparse_build.py), src/krn/quantization.py (new), src/krn/_internals/__init__.py, src/krn/_internals/unicode_tables.py (moved), src/krn/compiler/capture.py, src/krn/compiler/exits.py (new), src/krn/compiler/source.py, src/krn/_internals/nvvm/ (the NVVM printer), src/krn/compiler/ir.py, src/krn/emulator/emulate.py, src/krn/frontend/kernel.py, src/krn/frontend/memory.py, src/krn/frontend/numerics.py (split into types/), src/krn/frontend/tile.py, src/krn/frontend/tensor.py, src/krn/_internals/public_api.py (new), tests/public_api.json (new), tests/test_public_surface.py, tests/test_project_scope.py (new), tests/test_standard_modules.py (new), tests/kernels/control.py (new), tests/kernels/values.py (new), tests/frontend/test_control_flow.py (new), tests/frontend/test_values.py (new), tests/frontend/test_constants.py (new), tests/frontend/test_number_protocols.py (new), tests/frontend/test_framework_cases.py (new), tests/frontend/test_annotations.py (new), tests/frontend/test_array_meaning.py (new), tests/frontend/test_exports.py (new), tests/frontend/test_floating.py (new), tests/frontend/test_index_failures.py (new), tests/compiler/test_escape.py (new), tests/test_exports_honesty.py (new), tests/typing/ (new), src/krn/_internals/escape.py (new), tests/runtime/test_launch_validation.py (new), tests/helpers/units.py, pyproject.toml, README.md, CHANGELOG.md, examples/ (07_python_in_kernels.py, 08_helper_functions.py and the files that import moved names)

### [~] Agree on module ownership {#module-tree .contract}
Refs: 7, 8

#### [~] krn.types {#module-types}
Refs: 7, 8

##### [~] string {#module-string}
Depends: #module-integer
Refs: 7, 8

##### [-] tensor {#module-tensor}
Depends: #module-floating #module-string
Refs: 7, 8

#### [~] krn.math and krn.fast.math {#module-math}
Depends: #module-tensor
Refs: 7, 8

#### [~] krn.memory krn.groups krn.atomics {#module-execution}
Depends: #module-math
Refs: 7, 8

#### [~] krn.la krn.quantization krn.unicode {#module-libraries}
Depends: #module-runtime #num-native-partials
Refs: 7, 8

##### [!] Reserved modules {#lang-reserved-modules}
Depends: #lang-quantization-home
Refs: 7, 8

#### [~] Retrieval and serving {#module-extensions}
Depends: #lang-reserved-modules
Refs: 7, 8

#### [~] krn._internals {#module-internals}
Depends: #api-exports
Refs: 7, 8

#### [~] Move private packages {#lang-internals-move}
Depends: #api-client-check
Refs: 7, 8

### [~] Remove failing exports {#api-exports}
Depends: #api-dlpack-honesty #config-flat
Refs: 7, 8

### [~] Set module boundaries {#api-modules}
Refs: 7, 8

#### [~] Summaries and examples {#lang-module-summaries}
Depends: #lang-debug-module
Refs: 7, 8

### [~] Unify array meaning {#api-arrays}
Refs: 8, 40

#### [~] Array contract {#lang-array-contract}
Depends: #module-tensor
Refs: 8, 40

#### [~] Shape checking {#api-shapes}
Depends: #lang-array-contract
Refs: 8, 40

#### [~] View cases {#api-views}
Depends: #lang-array-contract #num-layout-scope
Refs: 8, 40

#### [~] Data launchers {#api-launchers}
Depends: #api-views
Refs: 8, 40

#### [~] Logical storage types {#api-packed}
Depends: #layout-packed-contract #layout-packed-writes #layout-packed-admission #module-floating #api-views
Refs: 8, 40, 199, 150

### [~] Complete useful Python gradually {#api-vocabulary}
Refs: 7, 8

#### [~] Control flow {#api-control}
Refs: 7, 8

##### [~] Loop conditions {#control-condition}
Depends: #tooling-hosts
Refs: 7, 8

#### [~] Constants and mutation {#api-constants}
Refs: 7, 8

##### [~] Struct configuration {#lang-const-struct}
Depends: #lang-const-inf
Refs: 7, 8

#### [~] Number protocols {#api-numbers}
Depends: #module-floating #lang-const-struct
Refs: 7, 8

#### [ ] Escape hatch {#api-escape}
Depends: #api-exports
Refs: 7, 8

#### [~] Framework contract audit {#api-framework-audit .research}
Refs: 7, 8

##### [~] Scalar promotion {#api-promotion-cases .contract}
Depends: #api-literal-decision #num-divzero-capture
Refs: 7, 8, 173, 175, 9, 449

##### [~] Index failures {#api-index-failures .contract}
Depends: #api-capture-effects
Refs: 7, 8, 174

#### [~] Vocabulary example {#lang-vocabulary-example}
Depends: #lang-match-runtime #lang-closures #lang-values-refusals #lang-const-struct #lang-debug-module
Refs: 7, 8

### [~] Project scope {#language-constraints}
Depends: #module-extensions
Refs: 101

### [ ] Kernels across notebook cells {#lang-notebook-names}
Depends: #lang-annotations-capture

### [~] Standard modules {#module-standard}
Depends: #control-loop-else #api-capture-effects
Refs: 7, 8

### [~] Public exports {#api-private-manifest .contract}
Refs: 7, 8

#### [~] Public definitions {#lang-public-definitions}
Depends: #module-internals
Refs: 7, 8

#### [~] Export manifest {#api-export-list .contract}
Depends: #module-internals #lang-public-definitions #api-exports
Refs: 7, 8

#### [~] External clients {#api-client-check .verify}
Depends: #api-export-list #lang-module-summaries #lang-debug-module
Refs: 7, 8

#### [~] Incomplete exports {#api-stub-honesty .verify}
Refs: 7, 8

#### [~] DLPack placeholder {#api-dlpack-honesty}
Depends: #api-stub-honesty
Refs: 40
