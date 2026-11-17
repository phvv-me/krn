## [~] Checked arithmetic {#checked-arithmetic}
Gate: Resolve domain and range failures in the language contract; reuse backend primitives only when their admitted behavior matches.

### [x] Observation boundary {#checked-error-boundary}
Depends: #math-domain-policy #error-transport-design
Refs: 352, 353, 456

Check active semantic operations before dependent effects, retain lane-local recovery and prior writes, and deliver uncaught errors at completion without claiming a globally earliest GPU failure.

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; two readers). Examples: 160:30-38 recover, a lane-local `except ValueError`, asserted at 93; 160:45-52 and 99, `finally` runs on caught lanes (count 1 each); 160:55-62 and 106-112, the uncaught lane 1 error is delivered bare at sync (109 == "negative input") and the other lanes keep their writes (112); 160:65-72 and 117-132, grouped failures with total_observed == 2 (122) and each failing lane keeping its write (132); 206:33-37 and 80-85, checked_mul overflow in lane 1 delivered as OverflowError "i8 multiplication overflows" (83), the failing lane stores nothing (84: out[1] == 0, a wrapped store would hold 44), lanes 0 and 2 keep 30 and 9 (84). Not shown: ACCEPT. Do clause no example shows: the CUDA row (silo). "Without claiming a globally earliest failure" is a non-claim and nothing asserts it either way.

### [~] Opaque operations {#checked-opaque-boundary}
Depends: #num-opaque #checked-error-boundary
Refs: 265, 268

Describe an opaque vendor GEMM as one semantic operation with qualified validation at its exposed boundary, refusing a request to inspect unavailable internal FMA states rather than equating output finiteness with proof of all internal intermediates.

Stated fields (manager, 2026-11-06). A field of an opaque entry's `ArithmeticSpec` that is `None` is unstated: the hardware leaves it to the call, and `violated_by` never counts it as a violation. The request path fills each unstated field from the call's own configuration before comparing. The cuBLASLt compute type gives `accumulate` (`COMPUTE_32F` is f32, `COMPUTE_16F` is f16), and so does the `mma.sync` accumulator type. So the native policy's default `accumulate=f32` admits cuBLASLt `COMPUTE_32F` and `mma.sync` with f32 accumulators, and refuses an f16-accumulating call with an explained error naming the field. A field that stays unstated after filling and that the request requires is refused as unstated, naming the field, never as violated.

### [~] Static widening {#checked-widening}
Depends: #api-shapes #complex-arithmetic #math-domain-policy
Refs: 434, 450

Resolve explicit complex and wider policies during specialization with stable output types and dtype-capability checks, testing annotation conflicts and values still outside the wider range.

### [x] Ceiling division {#cdiv-contract}
Depends: #num-divzero
Refs: 451, 452

Specify exact signed integer ceiling division, zero-divisor errors and bounded-result overflow before mapping cuda.tile.cdiv or triton.language.cdiv; keep host geometry independent of importing a GPU compiler.

### [x] Ceiling lowering {#cdiv-lowering}
Depends: #cdiv-contract #num-divzero-lowering
Refs: 451, 452

Reuse each admitted backend cdiv primitive with guards or an overflow-safe quotient/remainder fallback, checking 9/4→3, 8/4→2, -7/3→-2 and minimum-signed/-1 overflow.

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; two readers). Examples: 226:57 (cdiv of 9/4, 8/4, -7/3, 7/-1 equals [3, 2, -2, -7]); 226:68 ("i32 division overflows" asserted for the minimum over -1); 206:64 (cdiv equals Python's -(-x // y) for every sign); 206:77 (overflow message asserted). Not shown: Both devices. Silo-pending: the CUDA cdiv primitive.

### [x] Alignment range {#alignment-range}
Depends: #cdiv-lowering
Refs: 451, 452

Reuse ceiling division for alignment with positive-multiple validation and a checked final product, retaining focused independent boundary tests instead of replacing them with assertions about the helper implementation.

### [~] Cost of checks on tiles {#checked-cost}
Lane MG23 (2026-11-09, AIZK "krn checked tile arithmetic costs about 2× on memory-bound kernels") measured it on the M4 Pro. A checked i32 tile `a + b` runs 2.1× slower than an unchecked operation on a memory-bound 4096² kernel (58 basic blocks against 13, two report paths), and a checked narrowing `.to(T.u8)` runs 1.2× slower. The checks keep the per-lane frame (no full-tile private arrays), so the cost is the check itself. **Do.** After correctness everywhere (CONTRIBUTING rule 26), find why: report paths that block vectorized loads, the masked raise per element, or the overflow intrinsic's lowering. Bring the overhead down while keeping the exact exception semantics. Float atomic max and min now take a compare-and-swap loop on NVIDIA too (C4, 2026-11-09: native `atom.max.f32` drops a NaN contribution), so their cost under contention belongs here as well. **Check.** The same kernels within 1.2× of their unchecked twins, measured on apple_m4 and silo (the `krn.profile` protocol).

Triage, 2026-11-13 (owner: follow the recommendations; releases and commits are out of scope): the clause that gave tiles `math.wrapping_add`, `wrapping_sub`, `wrapping_mul`, `wrapping_neg` and `wrapping_cast` is cancelled, since `math-semantics.md` removes `wrapping_*` (the plain operators wrap, and the unchecked twins this item compares against are the plain operators). The measurement is built and card-ready, not tuned: `krn.profile.benchmark` over a 4096 by 4096 int32 tile add (`a + b` against `math.checked_add`) and a narrowing to uint8 (`.to(T.u8)` against `math.checked_cast`), 3 warm-up and 20 timed runs, each twin checked against NumPy first. The Mac sanity run (not the Check) read 1.7 to 1.9 times on apple_m4 and neon, so the speed work stays open and belongs to the speed phase. Next proof: the script on silo and apple_m4, then the report-path and masked-raise investigation.

State, 2026-11-13: measured on the M4 Pro: `checked_*` costs 1.7 to 1.9 times an unchecked tile operation; plain operators cost 1.00. Open: the same script on the cards.
