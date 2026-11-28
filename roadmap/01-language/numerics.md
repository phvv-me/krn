## [~] krn.configure — Numerical requirements {#numerics}
Gate: Owner discussion before changes to arithmetic or defaults.
Files: src/krn/compiler/contract.py (new), src/krn/compiler/arithmetic_spec.py (new), src/krn/compiler/envelope.py (new), src/krn/compiler/invariance.py (new), src/krn/compiler/resolve.py (new), src/krn/compiler/heuristics.py, src/krn/compiler/numerics.py, src/krn/compiler/ir.py, src/krn/compiler/capture.py, src/krn/_internals/nvvm/ (the NVVM printer), src/krn/compiler/validity.py, src/krn/compiler/errors.py, src/krn/emulator/emulate.py, src/krn/emulator/reduction.py, src/krn/emulator/checked.py (new), src/krn/runtime/settings.py, src/krn/runtime/runtime.py, src/krn/lib/lib.py, src/krn/lib/lib_cublaslt.py, src/krn/lib/lib_ours.py, src/krn/lib/lib_host.py, src/krn/lib/lib_blas.py, src/krn/lib/lib_accelerate.py, src/krn/lib/lib_mps.py, src/krn/backends/cuda_python.py, src/krn/cache/tuning.py, src/krn/dispatch/overloads.py, src/krn/math/__init__.py, src/krn/frontend/numerics.py, src/krn/facts/fast_math.py, src/krn/facts/targets.py, src/krn/facts/portability.py (new), src/krn/facts/opacity.py (new), src/krn/errors.py, src/krn/__init__.py, src/krn/frontend/tile.py, src/krn/frontend/tensor.py, pyproject.toml, tests/numerics/ (new folder), tests/compiler/, tests/emulator/, tests/fast/, tests/facts/, tests/frontend/, tests/lib/, tests/runtime/, tests/test_public_surface.py, tests/helpers/compare.py (new), tests/helpers/reference.py (new), README.md, CHANGELOG.md

### [~] Keep scalar meaning explicit {#num-scalars}
Refs: 1, 32, 4

#### [~] Empty mean {#num-zero}
Refs: 1, 32, 4

#### [-] Valid boxes in the emulator {#num-zero-box}
Depends: #num-zero
Refs: 1, 32, 4

#### [~] Dynamic empty mean {#num-zero-dynamic}
Depends: #error-records #error-policy #error-raise #num-zero-box #acc-defaults-surface #num-ir
Refs: 1, 32, 4

#### [~] Division and shifts {#num-divzero .contract}
Refs: 1, 32, 4

##### [-] Checked reference semantics {#num-divzero-oracle}
Depends: #num-padding-case
Refs: 1, 32, 4

##### [~] Capture-time semantics {#num-divzero-capture}
Refs: 1, 32, 4

##### [-] Checked lowering {#num-divzero-lowering}
Depends: #num-divzero-capture #error-raise #num-ir #num-zero-dynamic
Refs: 1, 32, 4

##### [~] Wrapping spelling {#num-divzero-wrapping}
Depends: #num-divzero-cases
Refs: 1, 32, 4

##### [~] Checked arithmetic cases {#num-divzero-cases}
Depends: #num-divzero-lowering
Refs: 1, 32, 4, 9

#### [~] FMA boundary {#num-fma}
Depends: #num-ir #acc-family-contract
Refs: 1, 32, 4, 265, 268

#### [~] Accuracy data {#num-accuracy}

**Do.** Record accuracy as structured data with a metric, a bound, a domain and an evidence status, distinguishing a guarantee, a vendor-tested limit and our measured sample. The group is done when its three children are.

##### [~] Measure independently {#accuracy-oracle}
Refs: 1, 32, 4, 60

##### [~] Fix acceptance criteria {#accuracy-tests}
Depends: #accuracy-contracts #accuracy-oracle
Refs: 1, 32, 4, 9

#### [~] Document the numerics {#num-docs}
Depends: #num-divzero-cases #num-zero-dynamic #acc-defaults-surface #num-product-boundary
Refs: 1, 32, 4, 197

### [~] Assign responsibility {#num-ownership}
Refs: 4, 2, 6

#### [~] Compiler contract {#num-ir}
Depends: #config-flat
Refs: 4, 2, 6, 197, 204

#### [~] Dispatch contract {#num-dispatch}
Depends: #num-ir #num-config-snapshot
Refs: 4, 2, 6

#### [~] Opaque instructions {#num-opaque}
Refs: 4, 2, 6

#### [-] Oracle boundaries {#num-emulator}

**Do.** The emulator defines language semantics; a target execution model may replay a known tree and rounding sequence. Native bulk operations need contract-aware comparison, not equality to one universal tree. Use independent accuracy checks so emulator and backend agreement cannot hide a shared bug. The group is done when both children are.

##### [-] Bitwise cases {#num-emulator-exact}
Depends: #num-ir
Refs: 4, 2, 6

##### [-] Native bulk cases {#num-emulator-bulk}
Depends: #num-ir #num-emulator-exact
Refs: 4, 2, 6

### [~] Configure reproducibility {#num-config}
Refs: 1, 2, 3, 4, 5

#### [~] Flat settings {#config-flat}
Refs: 1, 2, 3, 4, 5, 92

#### [~] Freeze each launch {#num-config-snapshot}
Depends: #config-flat #num-ir
Refs: 1, 2, 3, 4, 5

#### [~] Resolve requirements {#num-config-override}
Depends: #config-flat #num-ir #num-dispatch #num-repeatable #acc-family-contract
Refs: 1, 2, 3, 4, 5

#### [~] Bound repeatability {#num-config-envelope}
Depends: #num-repeatable #num-dispatch #num-config-override #num-native-mapping
Refs: 1, 2, 3, 4, 5

#### [~] Bound portability {#num-config-portable}
Depends: #num-portable #num-config-override #num-config-snapshot #num-denormals #num-opaque
Refs: 1, 2, 3, 4, 5

#### [~] Test useful promises {#num-config-cases}
Refs: 1, 2, 3, 5

##### [~] Promise table {#num-case-table}
Depends: #config-flat
Refs: 1, 2, 3, 5

##### [~] Elementwise add {#num-case-add}
Depends: #num-case-table #num-fma #num-config-portable
Refs: 1, 2, 3, 4, 5

##### [~] Reduction {#num-case-sum}
Depends: #num-case-table #num-padding-case #num-shape-case #acc-defaults
Refs: 1, 2, 3, 4, 5

##### [!] Tensor-core GEMM {#num-case-matmul}
Depends: #num-case-table #num-native-mapping #num-config-envelope #num-opaque
Refs: 1, 2, 3, 4, 5

##### [~] Atomic scatter {#num-case-scatter}
Depends: #num-case-table #num-repeatable
Refs: 1, 2, 3, 4, 5

##### [~] Math and solvers {#num-case-solver}
Depends: #num-case-table #accuracy-oracle #num-config-portable #num-emulator-exact #num-emulator-bulk
Refs: 1, 2, 3, 4, 5

### [~] Arithmetic families {#acc-family-contract .contract}
Depends: #acc-f32-decision #acc-result-decision #num-ir
Refs: 1, 173, 197, 204, 265, 268

### [~] Layout promise {#num-layout-scope .contract}
Depends: #num-invariance-claims #num-divzero-capture #num-zero
Refs: 7, 8

### [~] Native routine map {#num-native-mapping}
Depends: #acc-f32-decision #num-dispatch #num-config-override
Refs: 266, 265

### [~] Effective arithmetic {#num-effective-arithmetic}
Depends: #num-native-mapping #acc-family-contract #num-config-envelope
Refs: 272, 265

### [!] Partial reductions {#num-native-partials}
Depends: #acc-family-contract #num-native-mapping #num-effective-arithmetic
Refs: 269, 267

### [~] Nonfinite normalization {#num-softmax-nonfinite .contract}
Depends: #acc-defaults-capture #acc-defaults-surface #num-zero-dynamic #num-divzero-wrapping
Refs: 315, 333, 369
