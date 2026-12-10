## [~] Math coverage: every libdevice function, and Metal's {#math-coverage}

The table of every entry of NVIDIA's CUDA Math API with its krn spelling, or the reason it has none, is
[docs/cuda-math-api.md](../../docs/cuda-math-api.md) (generated on 2026-11-16; moved out of the roadmap on 2026-11-30).

Owner, 2026-11-09 (CONTRIBUTING rule 7): krn supports at least every libdevice function, each with a proper docstring. A fast form exists only where the hardware has the instruction; precise forms take software fallbacks where a target lacks them, as on Apple. Useful helpers (hashing, RNG) are welcome. Research: AIZK "krn math coverage research R3", with tables in /tmp/krn/research/R3/ (libdevice.tsv, metal.tsv).

### [~] Expose the catalog-only libm functions {#math-catalog-wrappers}
asin, acos, atan, atan2, fmod, frexp, nextafter, sincos (f32 and f64); erfinv, erfcinv, erfcx. They already lower; each needs a public operation and docstring.

### [x] Wire Metal's precise functions {#math-metal-wiring}
sinh, cosh, asinh, acosh, atanh, sinpi, cospi, tanpi, sincos on Apple. R4 confirmed every `air.<name>.f32` on the M4 Pro, at 2 to 4 ULP on 1M samples. sincos works only in its (float, float*) pointer form. A bogus name links fine and fails only at pipeline creation, so wiring must be tested by a real run.

### [~] Missing families {#math-missing-families}
- hyperbolic and pi-scaled trig;
- Bessel (j0, j1, jn, y0, y1, yn, i0, i1), lgamma, tgamma;
- normcdf, normcdfinv;
- logb, ilogb, modf, remainder, remquo, llrint, llround;
- isinf, signbit;
- hadd, uhadd, mul24, mulhi, mul64hi;
- public bit casts (float_as_int and the rest, plus `math.bitcast`);
- vsads and vsadu;
- fast.sincos.
Directed rounding stays NVIDIA-only, since MSL allows only round-to-nearest-even and toward zero. Algorithms per R3: Giles for erfinv, Cody for erfcx, Wichura AS 241 for normcdfinv, musl for the Bessel functions, SLEEF or CORE-MATH via float-float for gamma.

### [~] More precise composites {#math-precise-composites}
- expm1: port musl's float-only `expm1f` (MIT), against today's 4.56 ULP.
- erfc: replace the tail exp with a float-float exp, against today's 5.41 ULP.
- Apple pow, tan, atan2, atan and tanh (MSL bounds of 16, 6, 6, 5, 5 ULP): measured by lane R4 on the M4 Pro (AIZK "krn measurement R4"), exhaustive for unary functions and 50M pairs for binary ones:
  - pow 2.0, atan2 3.0, atan 3.0, tanh 3.0;
  - exp 2.0, log 3.0, sin 3.0 (corrected 2026-11-13, lane prims-b: the "3.0" for sin does not hold exhaustively; on apple_m4, precise row, over the zero and normal f32 inputs with a normal result the worst is 3.447 ULP at x = 1.7807753674227712e16 (bits 0x5a7d103b), and results above 3 ULP occur only for 16188.6 <= |x| <= 1.0382e34 (816 of 4,261,412,864 inputs); the CPU host's sin on neon over the same domain is 0.84581 ULP worst at x = 1.5256375801806806e21; software range reduction for huge arguments is a candidate for the precise path, not built; the native row keeps the device's behavior);

### [~] Helpers {#math-helpers}
- RNGs: Philox-4x32-10 (needs mulhi), Threefry, PCG32, SplitMix64, Squares.
- Hashes: MurmurHash3 and its fmix at 32 and 64 bits, xxHash 32 and 64, FNV-1a 32 and 64, CRC-32, CRC-32C and CRC-64, MD5, SHA-1 and SHA-2.
- Sequences and indexing: Sobol with Burley's Owen scrambling, Morton encoding, fastrange.
- Uniform floats from bits.
Constants come from the references, not from memory.

### [ ] Owner decisions {#math-coverage-decisions}
Decided 2026-11-09 (CONTRIBUTING rule 7):
- `round` rounds half to even (Python, NumPy); `round_away` rounds half away from zero (C, libdevice, MSL). Done by lane MG21; NVIDIA confirmation in card round C3.
- Metal's tan at 5 ULP is accepted, and pow, atan2, atan and tanh too (all measured at 3 ULP or less).
- exp, log, sin and the other transcendentals keep GPU (IEEE) results.
- References: firecrawl reads the vendor docs. Only PDFs it handles poorly (MSL spec, libdevice guide) go to krn/references/, read with pdftotext.

### [~] Docstrings follow IEEE {#math-ieee-docstrings}
Math-semantics rule 12 (owner, 2026-11-09) makes floating point IEEE. Docstrings that promise "a NaN argument raises ValueError" or "an infinite argument raises ValueError" (tanh, tan and others in src/krn/math) now state the IEEE result instead. Float-to-integer conversions keep their raise (rule 13).

### [~] Metal 4.1 and NVIDIA counterparts {#math-metal41}
Owner, 2026-11-09: MSL 4.1 (spec dated 2026-06-04, section 1.3) adds:
- bit `interleave` and `deinterleave` (section 6.4: Morton or Z-order on u8/u16/u32 pairs, which feeds #math-helpers);
- memory order (acquire, release) on barriers and atomics;
- packed block-scaling types and `tensor_blockwise`;
- a round-toward-zero default for float-to-float conversion;
- new Metal Performance Primitives matmul types.

### [~] Narrow and block-scaled formats on Apple and NVIDIA {#narrow-formats}
Owner, 2026-11-09: "we can support mxfp4 and nvfp4 then with a performance warning, try all these types out, checking the results and creating tests for this that run on apple and nvidia", and "check fp6 too".

### [~] Measured precision in the benchmark {#math-precision-metric}
NVIDIA tables, measured exhaustively on 2026-11-09 (card round C6), are bit-identical on sm_120a, sm_89 and sm_86. Precise forms: sin 1.50, cos 1.51, tan 3.10, tanh 1.81, exp 1.93, exp2 2.38, exp10 2.07, expm1 1.35, log 0.86, log2 0.91, log10 2.07, log1p 0.89, sqrt 0.5, rsqrt 1.49, cbrt 0.99, asin 1.36, acos 1.34, atan 1.21, sinh 2.94, cosh 2.33, asinh 1.74, acosh 2.10 and atanh 3.15 ULP.
- Fast cos: max absolute error 4.04e-7 on [-π, π], at the float32 nearest π/2, and 7.09e-7 on [-2π, 2π]. Both exceed NVIDIA's documented 2^-21.41 and 2^-20.5. A report to NVIDIA is drafted at /tmp/krn/issues/11-nvidia-cosf/REPORT.md; the owner files it. krn's fast cos row states the measured bounds.
- Fast sin is within both bounds (3.47e-7 and 6.50e-7).
