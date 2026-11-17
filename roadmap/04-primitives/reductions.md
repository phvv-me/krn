## [~] krn.math — Reductions and accumulators {#reductions}
Gate: M1 policies agreed; group semantics available.

### [~] Native cooperative tree {#reduce-native}
Depends: #group-cuda #group-metal #group-cpu
Refs: 61, 32, 26

Finish per-lane work, subgroup shuffle and shared combine. Record the actual order; current lane_reduce depends on launch lanes and a 32-lane tree.

Triage, 2026-11-12: partly built. Missing: derive the lane tree from the warp size.

### [x] Repeatable tree {#reduce-repeatable}
Depends: #num-ir #reduce-native
Refs: 61, 32, 26

Select a fixed algorithm within a declared envelope; prohibit unordered floating atomic completion and unrecorded autotuning.

### [~] Portable reduction subset {#reduce-portable}
Refs: 3, 5, 1

Start with sum for chosen formats; compare a canonical per-output tree with reproducible accumulators.

#### [~] Canonical tree {#reduce-canonical}
Depends: #num-shape-case #num-padding-case
Refs: 3, 5, 1

Index leaves by logical reduction position, independent of block/warp/batch shape. Map the same tree onto different hardware while preserving primitive semantics.

Triage, 2026-11-12: reopened, not built. ReductionOrder.CANONICAL is defined and checked (compiler/contract.py:60, 79, 97) and no printer or lowering emits it.

State, 2026-11-13: the canonical sum and scan are built (`compiler/numerics.py`, `frontend/groups/warp.py`; examples 215 and 452).

#### [x] Order-independent candidate {#reduce-accumulator}
Depends: #num-denormals
Refs: 3, 5, 1

Prototype binned or exact/superaccumulator algorithms where justified. A reproducible accumulator is not automatically a correctly rounded exact sum; specify the actual algorithm and bound.

#### [x] Special values {#reduce-special}
Refs: 3, 5, 1

Define NaN handling, signed zero, overflow and empty input before promising bitwise equality.

#### [~] Cost comparison {#reduce-cost}
Refs: 3, 5, 1

Measure overhead against native for matched correctness requirements, taking cuda.compute as the admitted CCCL baseline; do not extrapolate its NVIDIA-specific results to all vendors or GEMM.

Triage, 2026-11-12: reopened, not built. No cuda.compute or CCCL use in src, tests or examples; only the optional nvidia-cccl install extra (src/krn/hw/install.py).

State, 2026-11-13: active: the probe script is written. Open: its run on a card against cuda.compute.

### [x] Flexible accumulation {#accumulation}

Preserve dot(acc=...), reductions(dtype=..., acc=...) and matmul(accumulate=...); dtype controls result and default accumulation, while explicit acc independently overrides intermediate precision.

#### [x] Intermediate rounding {#acc-rounding}
Refs: 61, 32, 26, 265, 268

For native algorithms record documented rounding/storage guarantees without inventing an observable sequential tree. For an explicit accumulator, enforce its admitted intermediate precision and final conversion; fixed per-add or per-instruction rounding sequences require a separate stronger contract. Deliberate FP8 per-add accumulation is a composed operation, not cuBLASLt FAST_ACCUM.

#### [x] Native or composed {#acc-mapping}
Depends: #acc-defaults #acc-rounding
Refs: 61, 32, 26, 265, 268

Use native instructions or library algorithms only when their documented input, accumulator, partial-storage and output behavior satisfies the request. Constrain reduced-precision split-K schemes when required; compose with an explained performance warning or refuse otherwise. Do not silently weaken a requested accumulator or reproducibility guarantee.

#### [x] Accuracy cases {#acc-cases}
Depends: #acc-mapping
Refs: 61, 32, 26, 9

Use cancellation, ragged K, empty rows, overflow/subnormals and mixed-sign products. Compare against both independent mathematical reference and the selected execution model.
