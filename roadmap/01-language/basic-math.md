## [~] krn.math {#basic-math}
Refs: 101, 102, 104, 26, 32, 33

### [x] Numerical foundations {#done-numerics}
Refs: 101, 102, 104, 26, 32, 33

Historical implementation inventory; requalify the named paths at the current revision before claiming support. Strict scalar flags, explicit FMA, conversions, fast/strict separation, narrow conversions, raw SIMD intrinsics and tested noftz global add.

### [~] Recorded fixes {#done-fixes}
Refs: 101, 102, 104, 26, 32, 33

Ragged mean, Metal GELU, explicit FMA fallback loops, once-per-site warnings and dispatcher operand evaluation fixes were implemented; integrated checks remain due.

### [x] Scalar functions {#math-surface}
Depends: #num-divzero
Refs: 101, 102, 104, 26, 32, 33

Define the typed arithmetic, comparisons, conversions, min/max, transcendental and domain-error surface with explicit unsupported cases.

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; all 105 examples exit 0 on apple_m4 and neon). Examples: 203_numerics_math_max_and_min_match_the_builtins.py:66-67 (clamp with builtins and krn.math, equal to NumPy), 71 (n-ary max equal to numpy.maximum), 76-77 (n-ary min equal to numpy.minimum, and NaN propagated at 77); 205_numerics_measure_math_against_error_contracts.py:121-131 (IEEE special values, signed zeros, NaN for domain errors, asserted) and 179-183 (AMD refusal of fast.math.recip asserted by name, an explicit unsupported case); 204_numerics_round_len_and_infinity.py:25-29 and 67 (round keeps float32, ties to even, asserted against numpy.round).

### [~] Fast functions {#math-fast}
Depends: #math-surface
Refs: 101, 102, 104, 26, 32, 33

Give each krn.fast.math operation its own approximation and exceptional-value contract without a global fast-math switch.

Triage, 2026-11-13 (lane math-routes; owner: krn.fast prefers the hardware-native form and the 15 existing functions stay): four rules. (1) A bound is a number measured by an exhaustive or stated sample sweep on the device and stored in the `Approximation` object (ulp, sample); a vendor figure is never quoted as the bound. (2) A bound holds on a stated domain only; where the error is unbounded outside it (sin and cos on Apple and NVIDIA, near the zeros at large |x|) the row says so and names the precise function for large arguments. (3) Special values (inf, NaN, signed zero, subnormal inputs) are measured and stated, and the tests check finite outputs on the stated domain and the stated special values. (4) A target without a usable native form prints the precise function and the explain text says so. Measured on apple_m4, exhaustive over f32 patterns: `fast.exp` (air.fast_exp.f32) 63.82 ULP over every finite normal result (worst at x = -86.65 near the flush boundary) and 2.56 ULP for |x| < 2; `fast.exp2` 1.53; `fast.rsqrt` 0.82; `fast.log2` 2.97; `fast.sin` 2.75 and `fast.cos` 2.55 for |x| < 2 with unbounded error beyond (sin(1e9) = 0 against 0.5458); `fast.tanh` uses the precise air.tanh because air.fast_tanh returns NaN for large inputs (explain: "native fast tanh unusable on apple: precise form used"). The NVIDIA rows state card-measured figures (ex2 and rsqrt proven in card round 15; sin and cos carry the 2**-14.7 bound on [-100 pi, 100 pi] and unbounded beyond). Not yet re-checked: the Apple figures for sqrt, recip, div, tan, log10, exp10 and pow. Next proof: card round 16 for the new domain notes. Accuracy figures, 2026-11-13: the contract lives in the `Approximation` objects (`operation.py`: accuracy, relaxation, ulp, sample); there is no separate table (the `facts/fast_math.py` table was deleted by the MG6 migration). `tests/integration/test_accuracy_figures.py` checks that each figure is a number with its sample description, that `test_ulp_accuracy.py` (N4 for the 15 fast names, N5 for the strict libm functions) measures every figure, and that each operation's explain row names its route (native, built, composed, or the exact-implementation fallback), on apple_m4 and neon.

State, 2026-11-13: built: 15 fast functions with measured bounds on apple_m4, card-measured NVIDIA rows, and the precise form on the CPU (bounds in #native-only-capture-hook's correction note). Open: card round 16 for the domain notes; the Apple figures for sqrt, recip, div, tan, log10, exp10 and pow.

### [x] Independent references {#math-oracles}
Depends: #math-surface
Refs: 101, 102, 104, 26, 32, 33

Compare finite arithmetic and special cases against independent high-precision or exact references rather than treating the emulator as proof of itself.

### [x] Scientific operation inventory {#scientific-surface-ledger}
Refs: 101, 102, 104, 26, 32, 33, 235, 236, 222, 237

Classify NumPy SciPy and torch arithmetic by scalar elementwise operation, reduction, sampled integration, adaptive algorithm and solver; assign domain, shape, dtype, acc, error, oracle and target requirements before admitting each operation.

### [~] Complex primitives {#complex-arithmetic .contract}
Depends: #module-floating #math-surface
Refs: 124, 434

Define and qualify complex construction, real and imaginary extraction, conjugation, arithmetic and magnitude on admitted component dtypes, including robust division, exceptional values and target refusals before solvers consume them.

State, 2026-11-16 (evening): built on the Mac as #tower-complex records it. `c64` and `c128` values are a vector of their 2 parts on every printed dialect; construction, the parts, the conjugate, `+ - * /` (Smith's division), the modulus, 31 functions, tiles, conversions, scalar parameters and the reductions of a whole tensor run on `apple_m4` and `neon` against NumPy and mpmath, and `c128` is refused by name without `f64`. Open: a second reader, a card, and the complex literal.
State, 2026-11-16 (night): the 3 open points are closed. The complex literal, `==` and `!=`, 49 functions and the 3 `replace_*` functions that need no order run on the Mac and on both cards (`sm_89`, `sm_120a`), and 3 read-only reviews by a second reader are recorded in #tower-complex. A complex value with half precision parts (`c32`) is still refused by name: its component policy is the open decision of this item.

### [x] Domain errors {#math-domain-policy .contract}
Refs: 450, 218

Fail at the first invalid executed semantic operation in a lane by default, with explicit admitted policies for complex-domain evaluation, wider arithmetic or IEEE results.

- Use OverflowError for range overflow, ZeroDivisionError for division by zero and ValueError for invalid real-domain arguments; specify other NaN-producing arithmetic errors consistently in krn.errors.
- Already invalid NaN data cannot silently flow through a checked operation; finite arithmetic overflow and ordinary inexact rounding are distinct cases.
- Complex or wider policies determine operand and output types before launch, including positive inputs, and must satisfy explicit output annotations.
- Inactive masked lanes are not evaluated; valid infinity sentinels remain permitted until an executed operation is invalid.
- Fusion, reassociation and dead-code elimination must preserve observable checked operations and exception-handler behavior; a backend that cannot honor the requested checks refuses compilation.
