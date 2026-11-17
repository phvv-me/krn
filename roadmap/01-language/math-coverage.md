## [~] Math coverage: every libdevice function, and Metal's {#math-coverage}

Owner, 2026-11-09 (CONTRIBUTING rule 7): krn supports at least every libdevice function, each with a proper docstring. A fast form exists only where the hardware has the instruction; precise forms take software fallbacks where a target lacks them, as on Apple. Useful helpers (hashing, RNG) are welcome. Research: AIZK "krn math coverage research R3", with tables in /tmp/krn/research/R3/ (libdevice.tsv, metal.tsv).

Coverage on 2026-11-09: of 431 libdevice functions, 97 have a public krn name, 38 partial, 21 composable, 119 catalog-only, 156 missing.

State, 2026-11-13: children built or active (see each).

### [~] Expose the catalog-only libm functions {#math-catalog-wrappers}
asin, acos, atan, atan2, fmod, frexp, nextafter, sincos (f32 and f64); erfinv, erfcinv, erfcx. They already lower; each needs a public operation and docstring.

State, 2026-11-13: asin, acos, atan, atan2, fmod, frexp, nextafter, sincos, erfinv, erfcinv and erfcx are public operations in `krn.math`.

### [x] Wire Metal's precise functions {#math-metal-wiring}
sinh, cosh, asinh, acosh, atanh, sinpi, cospi, tanpi, sincos on Apple. R4 confirmed every `air.<name>.f32` on the M4 Pro, at 2 to 4 ULP on 1M samples. sincos works only in its (float, float*) pointer form. A bogus name links fine and fails only at pipeline creation, so wiring must be tested by a real run.

Triage, 2026-11-12: partly built. Missing: sincos public and mapped to air.sincos in pointer form; an apple_m4 run of each wired function against its reference.

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; two readers). Examples: 217:96 (sinh, cosh, asinh, acosh, atanh, sinpi, cospi, tanpi and both sincos outputs within 4 float32 spacings of float64); 221:67 (closed-form values within 4 spacings or 1e-7 absolute). Not shown: Every wired function and the public tuple-returning sincos run on both devices against references. Unshown: the (float, float*) pointer-form mapping of air.sincos, internal to the Metal backend.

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

State, 2026-11-13: built by the math lanes of 2026-11-13: hyperbolic and pi-scaled trig, Bessel of integer and real order, Airy, Fresnel, the gamma family, normal distribution functions, logb, ilogb, modf and remainder (`krn/math/bessel.py`, `gamma_function.py`, `normal.py`, `exponent_rounding.py`, `remainder.py` and neighbors), each checked against mpmath on the Mac. Open: the card rows (the Bessel set passed 7 of 7 on three cards in round 15).

### [~] More precise composites {#math-precise-composites}
- expm1: port musl's float-only `expm1f` (MIT), against today's 4.56 ULP.
- erfc: replace the tail exp with a float-float exp, against today's 5.41 ULP.
- Apple pow, tan, atan2, atan and tanh (MSL bounds of 16, 6, 6, 5, 5 ULP): measured by lane R4 on the M4 Pro (AIZK "krn measurement R4"), exhaustive for unary functions and 50M pairs for binary ones:
  - pow 2.0, atan2 3.0, atan 3.0, tanh 3.0;
  - exp 2.0, log 3.0, sin 3.0 (corrected 2026-11-13, lane prims-b: the "3.0" for sin does not hold exhaustively; on apple_m4, precise row, over the zero and normal f32 inputs with a normal result the worst is 3.447 ULP at x = 1.7807753674227712e16 (bits 0x5a7d103b), and results above 3 ULP occur only for 16188.6 <= |x| <= 1.0382e34 (816 of 4,261,412,864 inputs); the CPU host's sin on neon over the same domain is 0.84581 ULP worst at x = 1.5256375801806806e21; software range reduction for huge arguments is a candidate for the precise path, not built; the native row keeps the device's behavior);
  - tan 5.0, its only excess over 4 ULP being 74 huge-argument inputs.
  - Only tan needs an owner decision.
Verify with exhaustive float32 on the M4 Pro, with CORE-MATH as the oracle.

State, 2026-11-13: expm1 (fdlibm form, 0.813 ULP) and erfc (double-float tail, 1.95 ULP) measured on apple_m4.

### [~] Helpers {#math-helpers}
- RNGs: Philox-4x32-10 (needs mulhi), Threefry, PCG32, SplitMix64, Squares.
- Hashes: MurmurHash3 fmix32 and fmix64, xxHash, FNV-1a, CRC32.
- Sequences and indexing: Sobol with Burley's Owen scrambling, Morton encoding, fastrange.
- Uniform floats from bits.
Constants come from the references, not from memory.

State, 2026-11-13: Philox-4x32-10 (`krn.rng`) and seven hash functions (`krn.hashlib`) are built. Open: Threefry, PCG32, Squares, CRC32 and the sequence helpers.

### [ ] Owner decisions {#math-coverage-decisions}
Decided 2026-11-09 (CONTRIBUTING rule 7):
- `round` rounds half to even (Python, NumPy); `round_away` rounds half away from zero (C, libdevice, MSL). Done by lane MG21; NVIDIA confirmation in card round C3.
- Metal's tan at 5 ULP is accepted, and pow, atan2, atan and tanh too (all measured at 3 ULP or less).
- exp, log, sin and the other transcendentals keep GPU (IEEE) results.
- References: firecrawl reads the vendor docs. Only PDFs it handles poorly (MSL spec, libdevice guide) go to krn/references/, read with pdftotext.

Open:
- The NaN policy: raise on NaN as Python does unless the user calls `nan_to_num` first, or IEEE. Lane R5 surveys Python, NumPy, CUDA, ROCm, Metal, JAX and PyTorch and measures the checking cost on the M4 Pro. That feeds a formal math-semantics decision, where max and min against fmax and fmin are settled too.
- R5's first findings (AIZK "krn NaN policy study R5"): every GPU stack is IEEE-silent by default. Python raises in `/`, `**` and `math`, but not in `*`, `+` and `-`. A raise-based check per result costs 0 to 2% on memory-bound kernels (saxpy, GELU) on the M4 Pro; the compute-bound cost is still being measured. krn's AIR already sets `fast_math_disable`, and MSL's `fmax` and `max` return the non-NaN operand. The accepted `#math-domain-policy` (ValueError at the first invalid operation, ZeroDivisionError for `/0`) contradicts both today's IEEE float division and CONTRIBUTING 7's interim "transcendentals stay IEEE". The owner rules between raising (option A, R5's recommendation, with explicit `ieee_*` functions), IEEE inside with checks at stores (B), or the hybrid (C).

Decision, 2026-11-13 (owner: follow the recommendations; releases and commits are out of scope): CONTRIBUTING rule 12 (2026-11-09) supersedes the float clauses of math-domain-policy; correct that item's text accordingly.

### [~] Docstrings follow IEEE {#math-ieee-docstrings}
Math-semantics rule 12 (owner, 2026-11-09) makes floating point IEEE. Docstrings that promise "a NaN argument raises ValueError" or "an infinite argument raises ValueError" (tanh, tan and others in src/krn/math) now state the IEEE result instead. Float-to-integer conversions keep their raise (rule 13).

Triage, 2026-11-12: built, its proof to redo. No 'raises ValueError' in src/krn/math/__init__.py; the NaN and infinity docstrings (tanh, sin, cos, tan, inverse trig, sinh, cosh at lines 1560 to 1689) state IEEE results. The item has no Check line; the open part is owner review of the docstrings, so [~] is the right status, not [x]. Next proof: none; owner review of the docstrings.

### [~] Metal 4.1 and NVIDIA counterparts {#math-metal41}
Owner, 2026-11-09: MSL 4.1 (spec dated 2026-06-04, section 1.3) adds:
- bit `interleave` and `deinterleave` (section 6.4: Morton or Z-order on u8/u16/u32 pairs, which feeds #math-helpers);
- memory order (acquire, release) on barriers and atomics;
- packed block-scaling types and `tensor_blockwise`;
- a round-toward-zero default for float-to-float conversion;
- new Metal Performance Primitives matmul types.

A research lane compares each with NVIDIA:
- PTX `prmt`, `bfe` and `bfi`, and the bit-spreading composite for interleave;
- `ld.acquire`, `red.release` and `fence.acq_rel`;
- NVFP4 and MXFP8 on sm_100 and sm_120;
- `cvt.rz`.

It proposes the portable krn surface, per #portable-intrinsics.

R6 (AIZK "Metal 4.1 compute features against NVIDIA, for krn") proposes, in order:
1. `math.interleave_bits(even, odd)` for (u8, u8) → u16, (u16, u16) → u32 and (u32, u32) → u64; `math.deinterleave_bits(x)`, returning a tuple as frexp does; and `math.morton2(x, y)`. These are native on Metal 4.1, and a mask-and-shift spread on NVIDIA.
2. Re-check catalog.py:532, where Metal lowers acq_rel to seq_cst, against Metal 4.1's acquire and release.
3. Software NVFP4 and MX decode on Metal, with a `PerformanceWarning` (#narrow-formats).
4. tensor_blockwise and MPP matmul2d. These rest on a private `__tensorops_impl_*` ABI and wait.

The Metal Toolchain is installed (2026-11-09). Lane C read the AIR names from its headers (AIZK "Metal 4.1 AIR names from the installed toolchain headers"):
- air.interleave.i16/.i32/.i64 and air.deinterleave.*;
- air.pack.f.pn*/unpack for fp4 and fp8;
- order arguments on air.atomic.fence and air.wg.barrier;
- MPP `__tensorops_impl_*` symbols.

Every Metal 4.1 function gets an NVIDIA form (owner, 2026-11-09: "can we make nvidia software alternatives for the metal 4.1 functions"):
- interleave and deinterleave: a mask-and-shift spread (prmt for the first stage);
- packed fp4 and fp8: native cvt (fp8 from sm_89, fp4 from sm_100a/sm_120a), else krn's software conversion with a `PerformanceWarning` (#narrow-formats);
- memory order: native ld.acquire, st.release and fence.acq_rel;
- the block-scaled matmul: native mma on sm_120a/sm_100a, else dequantize plus MMA with a `PerformanceWarning`.
Also re-check krn's two-argument air.wg.barrier against Metal 4.1's three-argument form, and catalog.py:535's acq_rel claim.

Done by lane D (2026-11-09):
- `math.interleave_bits`, `deinterleave_bits` and `morton2` use the portable mask-and-shift body on every target (Stanford bit-hacks tables). They pass on the M4 Pro: every u8 pair, plus random and exhaustive u16, u32 and u64 values.
- Apple's native air.interleave and air.deinterleave rows wait for the AIR printer to print a vector argument and return (`<2 x i8>`). That is the open printer item.
- Also done: fast cos's measured bound; IEEE docstrings (22 functions); the precision metric reading float32 references.

Findings, 2026-11-11 (M4 Pro, applegpu_g16s, macOS 27.2.1, Xcode 27.1, Metal Toolchain 27A266a):
- **Interleave and deinterleave are not lowered on this GPU.** The spec (4.1, section 6.4) says "All OS: Metal 4.1 and later" with no GPU family, and the Feature Set Tables have no row for it. Apple's own compiler accepts it (`metal_config` enables it by `__METAL_VERSION__ == 410` only) and emits exactly the signatures we inferred: `i16 @air.interleave.i16(<2 x i8>)`, `i32 ...(<2 x i16>)`, `i64 ...(<2 x i32>)`, `<2 x i8> @air.deinterleave.i16(i16)`. The pipeline fails for every kernel with `AGXMetalG16X: Encountered unlowered function call to air.interleave.i16`, including a kernel Apple's compiler built; the same happens with Apple's triple `macosx27.2.0`. The names exist in the toolchain's generic `libapplegpu-nt.dylib` and in `libmetal.dylib`, not in `libapplegpu23-nt.dylib`, which lists g16s and g17p. No update is available. **Decision.** Keep the portable body; add an Apple native row only behind an Apple generation or OS minimum once a GPU that lowers it is verified (needs #op-vector-values). Feedback Assistant report written and independently reproduced (AIZK "krn Metal interleave unlowered"); the owner files it.
- **Memory order is usable on the M4**: see #apple-fences and #apple-barrier-scope. The Metal 4.1 barrier is `air.wg.barrier(flags, order, scope)`; krn's `catalog.py` claim that Metal lowers acq_rel to seq_cst is replaced by the measured facts there.
- **Other Apple natives that do lower** (probe 2026-11-11): `air.simd_*` reductions and scans, `air.popcount`, `clz`, `ctz`, `reverse_bits`, `mul_hi.{s,u}`, `hadd.{s,u}`, `rotate`; see #op-native-rows. The bare spellings `air.mul_hi.iN` and `air.hadd.iN` (without `.s` or `.u`) and `air.simd_broadcast` with an i32 index interrupt the Metal compiler service (unresolved, not proof of no support).

State, 2026-11-13: `interleave_bits`, `deinterleave_bits` and `morton2` run on both Mac devices through the composed route (example 490); Apple's native `interleave` is not lowered on the M4 Pro (Apple confirmed the bug; the Feedback Assistant report waits for the owner). Open: the other MSL 4.1 additions.

### [~] Narrow and block-scaled formats on Apple and NVIDIA {#narrow-formats}
Owner, 2026-11-09: "we can support mxfp4 and nvfp4 then with a performance warning, try all these types out, checking the results and creating tests for this that run on apple and nvidia", and "check fp6 too".

The formats:
- elements: f8e4m3fn, f8e5m2, f6e2m3, f6e3m2, f4e2m1, and e8m0 for scales;
- blocks (krn.quantization):
  - MXFP8, MXFP6 and MXFP4: OCP MX v1.0, an e8m0 scale per 32 elements;
  - NVFP4: e2m1 elements with an e4m3 scale per 16 elements, plus an fp32 tensor scale.

A form the target runs natively stays silent. A composed form raises a `PerformanceWarning` that names the format, the target, and the native target:
- NVIDIA: fp8 `cvt` from sm_89, and fp6 and fp4 from sm_100a and sm_120a. sm_86 composes them.
- Apple: composed, unless Metal 4.1's packed types are reachable from AIR (lane R6). Metal's blockwise scales are e8m0 per 32, so MX matches and NVFP4 is composed.

Phases:
- **F1, element conversions.** Every code of every element format decodes to f32, and f32 values (ties, saturation, NaN, infinity, subnormals) encode, on every device. The oracle is ml_dtypes.
- **F2, block quantize and dequantize.** For all four block formats, against a NumPy reference written from the OCP MX v1.0 spec and NVIDIA's NVFP4 definition.
- F1 and F2 done by lane B (2026-11-09), passing on the M4 Pro:
  - every code of e4m3fn, e5m2, e2m3, e3m2, e2m1 and e8m0 decodes, and values encode, exactly as ml_dtypes does (saturation by clipping; NaN in fp6 or fp4 maps to the largest positive value, per narrow.py);
  - `krn.quantization.quantize`/`dequantize` (MXFP8, MXFP6, MXFP4) and `quantize_nvfp4`/`dequantize_nvfp4` match the OCP MX v1.0 and NVFP4 references exactly. Outputs are arguments, the format is read from the dtypes, and the NVFP4 tensor scale comes from the caller;
  - each composed conversion raises a `PerformanceWarning` naming the native target (new nvvm/narrow_floats.py).
  Open:
  - NVIDIA's native `cvt` (fp8 from sm_89, fp6/fp4 from sm_100a/sm_120a) isn't lowered yet, so NVIDIA composes and warns too. The NVIDIA results wait for a card round.
  - Bugs found: a float32 constant isn't rounded to f32 before printing, so a double hex reaches LLVM and metal-as rejects it (the constant path); allocation.py:68 and tiles.py size sub-byte elements with `bits // 8` (0 bytes); capture.py `__all__` lists the undefined `narrow_encode` and `narrow_decode`; `narrow.refuse()` is dead; `Tile.quantize` and `QTile.dequantize` are still stubs.
- **F3, the block-scaled matmul.** Example 640: native block-scaled MMA on sm_120a and sm_100a; dequantize then MMA elsewhere, with a `PerformanceWarning`.

State, 2026-11-13: packed fp4 reads (`T.f4e2m1x2`, example 196) and the precision ladder (630) run on the Mac. Open: MXFP4 and NVFP4 matmul on the cards (the DMMA probe was never run).

### [~] Measured precision in the benchmark {#math-precision-metric}
NVIDIA tables, measured exhaustively on 2026-11-09 (card round C6), are bit-identical on sm_120a, sm_89 and sm_86. Precise forms: sin 1.50, cos 1.51, tan 3.10, tanh 1.81, exp 1.93, exp2 2.38, exp10 2.07, expm1 1.35, log 0.86, log2 0.91, log10 2.07, log1p 0.89, sqrt 0.5, rsqrt 1.49, cbrt 0.99, asin 1.36, acos 1.34, atan 1.21, sinh 2.94, cosh 2.33, asinh 1.74, acosh 2.10 and atanh 3.15 ULP.
- Fast cos: max absolute error 4.04e-7 on [-π, π], at the float32 nearest π/2, and 7.09e-7 on [-2π, 2π]. Both exceed NVIDIA's documented 2^-21.41 and 2^-20.5. A report to NVIDIA is drafted at /tmp/krn/issues/11-nvidia-cosf/REPORT.md; the owner files it. krn's fast cos row states the measured bounds.
- Fast sin is within both bounds (3.47e-7 and 6.50e-7).
- Metric fixes still due: round the float64 reference to float32 before comparing, so an overflow matches inf (fast recip and tan read inf). The crimson job needs a longer walltime than the default 30 minutes.
A benchmark metric that reports the measured ULP error per function and target against a CORE-MATH oracle, exhaustive for unary f32, sampled for binary functions. It replaces the bounds quoted from vendor docs.

State, 2026-11-13: the exhaustive float32 tables exist for NVIDIA (round C6), apple_m4 and now `neon`. Open: the benchmark column that publishes them.
