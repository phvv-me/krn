## [~] Checked arithmetic {#checked-arithmetic}
Gate: Resolve domain and range failures in the language contract; reuse backend primitives only when their admitted behavior matches.

### [x] Observation boundary {#checked-error-boundary}
Depends: #math-domain-policy #error-transport-design
Refs: 352, 353, 456

### [~] Opaque operations {#checked-opaque-boundary}
Depends: #num-opaque #checked-error-boundary
Refs: 265, 268

### [~] Static widening {#checked-widening}
Depends: #api-shapes #complex-arithmetic #math-domain-policy
Refs: 434, 450

### [x] Ceiling division {#cdiv-contract}
Depends: #num-divzero
Refs: 451, 452

### [x] Ceiling lowering {#cdiv-lowering}
Depends: #cdiv-contract #num-divzero-lowering
Refs: 451, 452

### [x] Alignment range {#alignment-range}
Depends: #cdiv-lowering
Refs: 451, 452

### [~] Cost of checks on tiles {#checked-cost}
Lane MG23 (2026-11-09, AIZK "krn checked tile arithmetic costs about 2× on memory-bound kernels") measured it on the M4 Pro. A checked i32 tile `a + b` runs 2.1× slower than an unchecked operation on a memory-bound 4096² kernel (58 basic blocks against 13, two report paths), and a checked narrowing `.to(T.u8)` runs 1.2× slower. The checks keep the per-lane frame (no full-tile private arrays), so the cost is the check itself. **Do.** After correctness everywhere (CONTRIBUTING rule 26), find why: report paths that block vectorized loads, the masked raise per element, or the overflow intrinsic's lowering. Bring the overhead down while keeping the exact exception semantics. Float atomic max and min now take a compare-and-swap loop on NVIDIA too (C4, 2026-11-09: native `atom.max.f32` drops a NaN contribution), so their cost under contention belongs here as well. **Check.** The same kernels within 1.2× of their unchecked twins, measured on apple_m4 and silo (the `krn.profile` protocol).
