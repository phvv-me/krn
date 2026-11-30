## [~] krn.configure — Numerical requirements {#numerics}
Gate: Owner discussion before changes to arithmetic or defaults.
Files: src/krn/compiler/contract.py (new), src/krn/compiler/arithmetic_spec.py (new), src/krn/compiler/envelope.py (new), src/krn/compiler/invariance.py (new), src/krn/compiler/resolve.py (new), src/krn/compiler/heuristics.py, src/krn/compiler/numerics.py, src/krn/compiler/ir.py, src/krn/compiler/capture.py, src/krn/_internals/nvvm/ (the NVVM printer), src/krn/compiler/validity.py, src/krn/compiler/errors.py, src/krn/emulator/emulate.py, src/krn/emulator/reduction.py, src/krn/emulator/checked.py (new), src/krn/runtime/settings.py, src/krn/runtime/runtime.py, src/krn/lib/lib.py, src/krn/lib/lib_cublaslt.py, src/krn/lib/lib_ours.py, src/krn/lib/lib_host.py, src/krn/lib/lib_blas.py, src/krn/lib/lib_accelerate.py, src/krn/lib/lib_mps.py, src/krn/backends/cuda_python.py, src/krn/cache/tuning.py, src/krn/dispatch/overloads.py, src/krn/math/__init__.py, src/krn/frontend/numerics.py, src/krn/facts/fast_math.py, src/krn/facts/targets.py, src/krn/facts/portability.py (new), src/krn/facts/opacity.py (new), src/krn/errors.py, src/krn/__init__.py, src/krn/frontend/tile.py, src/krn/frontend/tensor.py, pyproject.toml, tests/numerics/ (new folder), tests/compiler/, tests/emulator/, tests/fast/, tests/facts/, tests/frontend/, tests/lib/, tests/runtime/, tests/test_public_surface.py, tests/helpers/compare.py (new), tests/helpers/reference.py (new), README.md, CHANGELOG.md

### [x] Define the promises {#num-scope .contract}

#### [x] Native default {#decision-native .decision}

#### [x] Written-order test {#num-scope-order}

#### [~] Native policy {#num-native}
Depends: #num-ir #acc-family-contract #num-fma

#### [~] Repeatable policy {#num-repeatable}
Depends: #num-ir #num-config-snapshot

#### [~] Portable policy {#num-portable}
Depends: #num-ir #num-denormals

#### [~] Name allowed changes {#num-invariance}

**Do.** Make each invariance claim separate: batching (`BATCH`), layout (`LAYOUT`), tiling (`TILING`), partitioning (`PARTITION`) and software upgrades (`SOFTWARE`). A claim preserves the same logical inputs and output; changing the reduction length generally changes the problem, so no claim covers it. The definitions are the docstrings of the `Invariance` members that `#config-flat` creates; the registry and the check are `#num-invariance-claims`; the two cases below test them. The group is done when its three children are.

##### [x] Invariance claims {#num-invariance-claims}
Depends: #num-ir #num-config-snapshot #num-repeatable

##### [x] Batch case {#num-shape-case}
Depends: #num-invariance-claims

##### [x] Padding case {#num-padding-case}

### [~] Keep scalar meaning explicit {#num-scalars}

#### [~] Empty mean {#num-zero}

#### [-] Valid boxes in the emulator {#num-zero-box}
Depends: #num-zero

#### [~] Dynamic empty mean {#num-zero-dynamic}
Depends: #error-records #error-policy #error-raise #num-zero-box #acc-defaults-surface #num-ir

#### [~] Division and shifts {#num-divzero .contract}

##### [-] Checked reference semantics {#num-divzero-oracle}
Depends: #num-padding-case

##### [~] Capture-time semantics {#num-divzero-capture}

##### [-] Checked lowering {#num-divzero-lowering}
Depends: #num-divzero-capture #error-raise #num-ir #num-zero-dynamic

##### [~] Wrapping spelling {#num-divzero-wrapping}
Depends: #num-divzero-cases

##### [~] Checked arithmetic cases {#num-divzero-cases}
Depends: #num-divzero-lowering

#### [~] FMA boundary {#num-fma}
Depends: #num-ir #acc-family-contract

#### [~] Accuracy data {#num-accuracy}

**Do.** Record accuracy as structured data with a metric, a bound, a domain and an evidence status, distinguishing a guarantee, a vendor-tested limit and our measured sample. The group is done when its three children are.

##### [x] Audit missing contracts {#accuracy-contracts}

##### [~] Measure independently {#accuracy-oracle}

##### [~] Fix acceptance criteria {#accuracy-tests}
Depends: #accuracy-contracts #accuracy-oracle

#### [x] Subnormal handling {#num-denormals}
Depends: #num-ir #num-config-snapshot #num-invariance-claims

#### [~] Document the numerics {#num-docs}
Depends: #num-divzero-cases #num-zero-dynamic #acc-defaults-surface #num-product-boundary

### [~] Assign responsibility {#num-ownership}

#### [~] Compiler contract {#num-ir}
Depends: #config-flat

#### [~] Dispatch contract {#num-dispatch}
Depends: #num-ir #num-config-snapshot

#### [~] Opaque instructions {#num-opaque}

#### [-] Oracle boundaries {#num-emulator}

**Do.** The emulator defines language semantics; a target execution model may replay a known tree and rounding sequence. Native bulk operations need contract-aware comparison, not equality to one universal tree. Use independent accuracy checks so emulator and backend agreement cannot hide a shared bug. The group is done when both children are.

##### [-] Bitwise cases {#num-emulator-exact}
Depends: #num-ir

##### [-] Native bulk cases {#num-emulator-bulk}
Depends: #num-ir #num-emulator-exact

### [~] Configure reproducibility {#num-config}

#### [~] Flat settings {#config-flat}

#### [~] Freeze each launch {#num-config-snapshot}
Depends: #config-flat #num-ir

#### [~] Resolve requirements {#num-config-override}
Depends: #config-flat #num-ir #num-dispatch #num-repeatable #acc-family-contract

#### [~] Bound repeatability {#num-config-envelope}
Depends: #num-repeatable #num-dispatch #num-config-override #num-native-mapping

#### [~] Bound portability {#num-config-portable}
Depends: #num-portable #num-config-override #num-config-snapshot #num-denormals #num-opaque

#### [~] Test useful promises {#num-config-cases}

##### [~] Promise table {#num-case-table}
Depends: #config-flat

##### [~] Elementwise add {#num-case-add}
Depends: #num-case-table #num-fma #num-config-portable

##### [~] Reduction {#num-case-sum}
Depends: #num-case-table #num-padding-case #num-shape-case #acc-defaults

##### [!] Tensor-core GEMM {#num-case-matmul}
Depends: #num-case-table #num-native-mapping #num-config-envelope #num-opaque

##### [~] Atomic scatter {#num-case-scatter}
Depends: #num-case-table #num-repeatable

##### [~] Math and solvers {#num-case-solver}
Depends: #num-case-table #accuracy-oracle #num-config-portable #num-emulator-exact #num-emulator-bulk

### [x] Defaults and result type {#acc-defaults .contract}
Depends: #acc-f32-decision #acc-result-decision #num-ir

#### [~] Capture and lower acc and dtype {#acc-defaults-capture}

#### [~] Typed fluent surface {#acc-defaults-surface}
Depends: #acc-defaults-capture #num-zero

### [x] Native matrix arithmetic {#acc-f32-decision .decision}

### [x] Result dtype {#acc-result-decision .contract}

### [x] Accumulator-only result {#acc-only-result-decision .contract}

### [~] Arithmetic families {#acc-family-contract .contract}
Depends: #acc-f32-decision #acc-result-decision #num-ir

### [x] Tiling invariance {#num-tiling-case .verify}
Depends: #num-config-portable #num-invariance-claims

### [~] Layout promise {#num-layout-scope .contract}
Depends: #num-invariance-claims #num-divzero-capture #num-zero

### [~] Native routine map {#num-native-mapping}
Depends: #acc-f32-decision #num-dispatch #num-config-override

### [~] Effective arithmetic {#num-effective-arithmetic}
Depends: #num-native-mapping #acc-family-contract #num-config-envelope

### [!] Partial reductions {#num-native-partials}
Depends: #acc-family-contract #num-native-mapping #num-effective-arithmetic

### [x] Product boundary {#num-product-boundary}
Depends: #acc-family-contract

### [~] Nonfinite normalization {#num-softmax-nonfinite .contract}
Depends: #acc-defaults-capture #acc-defaults-surface #num-zero-dynamic #num-divzero-wrapping

### [x] Decided: Acc scope {#num-decision-acc-scope .decision}

f32 reduction defaults apply to float inputs of at most 32 bits. An f64 or 64-bit integer input needs an explicit `acc=`. Integer sum and prod stay integer, with checked overflow. Taken by the manager on 2026-11-05 under the owner's rule to decide details while building; the owner may reverse it at the milestone review.

### [x] Decided: Wrapping {#num-decision-wrapping .decision}

Explicit modular arithmetic is the `krn.math.wrapping_*` family (add, sub, mul, neg, shl, cast); no flag, no wrapping type. Taken by the manager on 2026-11-05 under the owner's rule to decide details while building; the owner may reverse it at the milestone review.

### [x] Decided: Index math {#num-decision-index-math .decision}

User-written integer arithmetic is always checked; compiler-generated address math is validated once at launch. Taken by the manager on 2026-11-05 under the owner's rule to decide details while building; the owner may reverse it at the milestone review.

### [x] Decided: Padded rows {#num-decision-padded-rows .decision}

Padded rows are invalid lanes, neither evaluated nor stored; a logical row with zero valid lanes raises ZeroDivisionError. Taken by the manager on 2026-11-05 under the owner's rule to decide details while building; the owner may reverse it at the milestone review.
