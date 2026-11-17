## [ ] The surface of `krn.math`: one name a function, variants as arguments, general over ℂ {#math-surface .research}

**Owner, 2026-11-17.** "We also need to extend krn.math to accept complex or real types as much as possible with type casts where needed so the functions are as general as they can be, measuring their precision throughout. Instead of making isnan, isinf, etc, can't we just have a general is_ method that we can [use] flags to check like krn.nan | krn.inf | krn.normal | krn.subnormal and even build python magic methods for eq and so on? The word is in python actually makes reference to the memory address... Can we generalize a bit further and instead of several variations of a function, make them into arguments properly, like [an] argument for the rounding format. Also, we should try to make the functions not support fp but Complex, converting to int, uint and so on as needed properly where needed, maximizing precision and speed. [...] Do we really need env vars? Can't we just set things properly via configure()? What does the fp128 in c++ lower [to]? I think we can compile using Nvidia headers, cuda-python, and c types and tools. Keep track of all bugs to send to apple, Nvidia and so on. We need to define the set of krn.math functions we must support and start with scalar to scalar functions, then going to functions applied from and to vectors and so on."

This page is the plan for that message. It follows the number tower ([number-tower.md](number-tower.md)), whose table of every function in every number type (T5) is the instrument that measures each step here.

### Answers {#surface-answers}

- **`is` cannot be given a meaning.** Python's `is` compares identity and no class can change it, so the test is a method, `x.is_(T.nan | T.inf)`, and a function, `math.is_(x, classes)`.
- **`==` should not test a class.** `x == T.inf` would be true for minus infinity too, where `x == math.inf` is not, and `x == T.nan` would be true where IEEE says a NaN equals nothing. One spelling with 2 meanings is a trap, so the classes are not compared with `==`. What Python does let a class answer is `in`: a class is a set of values, and `x in T.nan | T.inf` reads as what it is. That spelling is offered as a second step (S2), after the method.
- **Environment variables: krn needs none of its own.** It reads 5: `KRN_TARGET`, `KRN_CACHE_DIR`, `KRN_DEBUG_KEEP`, `KRN_DEBUG_DUMP_DIR` and `KRN_DEBUG_DIAG`. Each only seeds a setting that `krn.configure()` already sets (`run.target`, `cache.dir`, `debug.keep`, `debug.dump_dir`, `debug.diagnostics`). What still leans on them is 3 of krn's own tools, which steer a child process that runs a script they did not write: `_internals/release/verify.py` (a user's script, run twice in an empty environment with `KRN_TARGET`), `_internals/repeats/runs.py` (`KRN_CACHE_DIR` and `KRN_TARGET` for each repeat) and `_internals/reproduce.py` (the command it prints). Those can start the child through a 3-line launcher that calls `krn.configure(...)` and then runs the script, so the variables are a convenience and not a need. The tests read 5 more: `KRN_HARDWARE`, `KRN_BACKEND`, `KRN_MIRROR`, `KRN_RELEASE` and `KRN_RELEASE_INDEX`. The variables krn reads and does not own stay: `CUDA_VISIBLE_DEVICES`, `HIP_VISIBLE_DEVICES`, `ZE_AFFINITY_MASK`, `CUDA_PATH`, `ROCM_PATH`, `HIP_PATH`, `LD_LIBRARY_PATH` and `PYTHONBREAKPOINT` belong to the vendors and to Python. Step S7 removes the 10.
- **What `fp128` lowers to.** No GPU has a 128-bit float instruction. Measured on the RTX 5080 (#tower-f128): `fp128` addition, multiplication and division written in NVVM IR compile into integer code, 1,739 lines of PTX for the 3. In CUDA C++ the type is `__float128` (NVRTC's `--device-float128`), its arithmetic takes the same path, and its 46 functions (`__nv_fp128_sqrt` and the rest) are integer code that ships inside the C++ compiler (`cicc`, `libnvrtc.so`) and in no device library, which is why a call from krn's IR does not link. So `f128` is a software number type whichever way it is reached, by estimate 30 to 100 times slower than `f64`. Reaching the 46 functions means compiling a C++ unit that includes NVIDIA's header and forwards each function, through NVRTC in cuda-python, and linking the result into krn's kernel. That unit is about 46 generated lines of C++, which the rule against C++ written by us forbids today (S8 waits on the owner's word for exactly that).

### What `krn.math` holds today {#surface-inventory}

Counted from `math.__all__` and the ledger of the math table on 2026-11-17 (`/tmp/krn/inventory/inventory.py`, kept beside this study's evidence).

- 413 public names, 375 distinct functions: 38 names are a second or third name of the same function (`abs`, `absolute` and `fabs`; `acos` and `arccos`; `chebyt` and `eval_chebyt`; `legendre`, `eval_legendre` and `legendre_p`; `ldexp`, `scalbn` and `scalbln`; `round`, `rint` and `nearbyint`).
- 5 constants (`e`, `pi`, `tau`, `inf`, `nan`).
- 346 names have a cell in the table, a function of one number type. By the sets that lower somewhere today:

| Takes | One operand to one result | Other shapes | Names |
|---|---|---|---|
| ℂ, ℝ and ℤ | 13 | 6 | 19 |
| ℂ and ℝ | 41 | 8 | 49 |
| ℝ and ℤ | 12 | 31 | 43 |
| ℝ only | 70 | 147 | 217 |
| No type lowers | | 18 | 18 |

- 62 names have no cell: 59 fix every operand's type in their name or signature (`bswap32`, `mulhi`, `float_as_int`, `lop3`, the tables of zeros and roots), and 3 take a type or a packed word (`bitcast`, `checked_cast`, `unpack`).

So 217 of 346 functions take real floats only, and 59 names spell a type that an argument's type already says.

### The rules {#surface-rules}

1. **One function has one name.** A second name is kept only where both are standard and widely written (R4 below lists which).
2. **A variant is an argument.** Where 2 functions differ by a mode (the side a rounding goes to, what an overflow does, a class of values, a direction, a complement, a scale), there is one function and the mode is an argument that capture reads as a constant. It costs nothing at run time: capture picks the row the mode names, the same row the separate name has today.
3. **A type is not part of a name.** `bswap(x)` reads the width from `x`; `mulhi(a, b)` the width and the sign.
4. **A function takes every number type it has an honest result for.** The bound of a function is the largest of ℂ, ℝ, ℤ and ℕ that its mathematics is defined over, and each type lowers to its fastest exact route (#tower-form).
5. **A conversion follows one written rule, and the route names it.** A function whose result is no integer, given an integer, converts the operand to the narrowest float type that holds every value of the operand's type: `u1`, `i8` and `u8` to `f16`; `i16` and `u16` to `f32`; `i32` and `u32` to `f64`. `i64` and `u64` convert to `f64`, which rounds values past 2**53, with a `PrecisionWarning`. The result has the float type. Where the target lacks that float (an `i32` on Metal needs `f64`) the call is the compile error it is for any missing type, and its way out is `x.to(T.f32)`. This is NumPy's rule for the same call, and it replaces "nothing converts" for this one direction; a float is still never converted to an integer, and 2 floats of different types still never mix.
6. **A real result of a real operand stays real.** `sqrt` of a negative `f32` is a NaN, as IEEE says; the complex root is asked for with a complex operand.
7. **Every cell that this page adds is measured.** A function is not general in a type until its cell has a reference and a bound in the math table.

### The set {#surface-set}

The set `krn.math` must support, by the shape of the function. Scalar to scalar comes first (A to D), then functions of several results (E), then functions over the elements of a vector (F). "Today" counts names; "then" counts names after rules 1 to 3. Both columns are read by hand from the list of names and may be off by a few in a row; the manifest gives the exact count as each step lands.

**A. Elementary functions, one or more scalars to one scalar. Bound ℂ unless noted. Must lower in every type of the bound on every target that has the type.**

| Group | Functions | Today | Then |
|---|---|---|---|
| Arithmetic with a mode | `add`, `sub`, `mul`, `div`, `fma`, `recip`, `sqrt`, `rsqrt`, `cbrt`, `rcbrt` (ℝ), `avg`, `abs_diff`, `fdim`, `mean`; each of the first 7 takes `rounding`, and `add`, `sub`, `mul`, `neg`, `abs`, `shl` take `overflow` | 21 directed, 6 checked, 2 saturating, 14 plain | 16 |
| Exponentials and logarithms | `exp`, `exp2`, `exp10`, `expm1`, `log`, `log2`, `log10`, `log1p`, `logaddexp`, `logaddexp2`, `pow`, `float_power`, `powm1`, `xlogy`, `xlog1py`, `exprel`, `ldexp`, `logb` | 21 | 18 |
| Trigonometric | `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `atan2` (ℝ), `sinpi`, `cospi`, `tanpi`, `sinc`, `cosm1`, `sindg`, `cosdg`, `tandg`, `cotdg`, `deg2rad`, `rad2deg`, `radian`, `hypot`, `rhypot` | 31 | 21 |
| Hyperbolic | `sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh` | 9 | 6 |
| Parts of a number | `abs`, `sign`, `copysign`, `conj`, `real`, `imag`, `angle`, `signbit`, `nextafter` (ℝ), `spacing` (ℝ) | 13 | 10 |
| To a whole number (ℝ) | `round(x, rounding)`, with `floor`, `ceil` and `trunc` kept as its 3 named modes; `fmod`, `remainder`, `heaviside` | 15 | 7 |
| Classes of a value | `is_(x, classes)` | 3, and no test for normal, subnormal or zero | 1 |
| Choosing | `where`, `min`, `max`, `fmin`, `fmax`, `clip`, `relu`, `lerp`, `inverse_lerp`, `in_range` | 10, and 7 `replace_*` | 10 |
| Activations | `sigmoid` (`expit`), `log_expit`, `logit`, `softplus`, `silu`, `gelu`, `huber`, `pseudo_huber` | 8, and 8 with a type in the name | 8 |
| Series of written coefficients (ℝ) | `polyval(x, (c0, ..., cn))` and `chebval(x, (c0, ..., cn))`, with the names and the order of `numpy.polynomial`; the coefficients are a tuple written at the call, and the call is the kernel's own arithmetic | 2, built 2026-11-17 (#tower-groups) | 2 |

**B. Integer and bit functions, scalar to scalar. Bound ℤ or ℕ.**

| Group | Functions | Today | Then |
|---|---|---|---|
| Counting bits | `popc`, `clz`, `ffs`, `fns`, `brev`, `bswap` | 9 | 6 |
| Fields and shifts | `bfe`, `bfi`, `funnelshift(lo, hi, shift, direction, clamp)`, `lop3`, `byte_perm`, `interleave_bits`, `deinterleave_bits`, `morton2` | 11 | 8 |
| Wide products and sums | `mulhi`, `mul24`, `hadd` (an `avg` with `rounding`), `sad`, `dp2a`, `dp4a` | 14 | 6 |
| Number theory | `gcd`, `lcm`, `cdiv` | 3 | 3 |
| Bits of a float | `bitcast(x, T)` | 7 | 1 |

**C. Special functions, scalars to one scalar. Bound ℝ today; ℂ is a later step (S6) and only where SciPy has the complex function.**

| Group | Functions | Today | Then |
|---|---|---|---|
| Gamma and beta | `gamma`, `gammaln`, `gammasgn`, `rgamma`, `digamma`, `polygamma`, `multigammaln`, `beta`, `betaln`, `poch`, `factorial(n, k)`, `binom`, `comb`, `perm`, `stirling2` | 20 | 15 |
| Incomplete gamma and beta | `gammainc`, `betainc`, each with `upper` and `inverse` | 8 | 2 |
| Error and normal | `erf`, `erfc`, `erfcx`, `erfi`, `erfinv`, `erfcinv`, `dawsn`, `ndtr`, `log_ndtr`, `ndtri`, `ndtri_exp`, `owens_t`, `voigt_profile`, `wrightomega`, `lambertw`, `lambertw_minus_one` | 16 | 16 |
| Distributions | `bdtr`, `nbdtr`, `pdtr`, `chdtr`, `fdtr`, `gdtr`, each with `upper`; `stdtr` | 13 | 7 |
| Bessel | `j0`, `j1`, `jn`, `jv`, `y0`, `y1`, `yn`, `yv`, `i0`, `i1`, `iv`, `k0`, `k1`, `kn`, `kv`, with `scaled`; `airy_ai`, `spence`, `zeta`, `zetac`, `expn`, `exp1`, `expi` | 25 | 23 |
| Elliptic | `ellipk`, `ellipkm1`, `ellipe`, `ellipkinc`, `ellipeinc`, `elliprc`, `elliprd`, `elliprf`, `elliprg`, `elliprj`, `agm` | 11 | 11 |
| Orthogonal polynomials | `chebyshev(n, x, kind, shifted)`, `legendre`, `laguerre`, `genlaguerre`, `hermite`, `hermitenorm`, `gegenbauer`, `jacobi`, each with `shifted` where it has one; `assoc_legendre_p`, `sph_legendre_p`, `lpmv` | 49 | 11 |
| Hypergeometric and the rest | `hyp0f1`, `hyp1f1`, `hyp2f1`, `hyperu`, `entr`, `rel_entr`, `kl_div`, `boxcox`, `boxcox1p`, `inv_boxcox`, `inv_boxcox1p`, `diric`, the Mathieu, parabolic cylinder and spheroidal families | 30 | 30 |

**D. Conversions.** `x.to(T, rounding, overflow)` is the one conversion: it replaces `lrint`, `llrint`, `lround`, `llround` (a float to an integer on a named side) and `checked_cast`.

**E. One scalar to several.** `sincos`, `sincospi`, `frexp`, `modf`, `remquo`, `fresnel`, `sici`, `shichi`, `ellipj`, `airy` (with `scaled`), `pbdv`, `pbvv`, `pbwa`, and the Mathieu and spheroidal pairs: 20 today, 19 then. Same bound and same rules as the function of one result.

**F. Over the elements of a vector.** After A to E hold. (1) A vector to a scalar: `sum`, `dot`, `norm(*x)` and `rnorm(*x)` (which take `norm3d`, `norm4d`, `rnorm3d`, `rnorm4d` and `hypot` as their cases of 2, 3 and 4 operands), `mean`, `min`, `max`, `logsumexp`. (2) A vector to a vector: `softmax`, `log_softmax`, `cumsum`, `normalize`. (3) A count to a vector: the 26 tables of zeros and roots (`jn_zeros`, `roots_legendre`), which take no operand of a number type and return a host table today. (4) Packed words (`pack`, `unpack`, `vsads`, `vsadu`): a vector of 2 or 4 lanes in one word. F is specified when A to E are measured; its functions exist today in `krn.math`, `krn.linalg` and the reductions of a tile, and the first step is to say which module owns each.

Rules 1 to 3 take the 413 names to about 275 with no function lost. The table of CUDA's Math API ([cuda-math-api.md](cuda-math-api.md)) keeps a row for every CUDA name with its krn spelling, so a name that leaves `krn.math` stays findable from the name CUDA gives it.

### The arguments {#surface-arguments}

Each is a value of `krn.types`, read as a constant when the kernel is captured.

| Argument | Values | Meaning | Replaces |
|---|---|---|---|
| `rounding` | `T.rn`, `T.rd`, `T.ru`, `T.rz`, and `T.ra` for ties away from zero | the side an inexact result goes to; `T.rn` is the default and is the plain operation | the 21 `_rd`, `_ru`, `_rz` names; `rint`, `nearbyint`, `round_away`; `lrint`, `llrint`, `lround`, `llround` |
| `overflow` | `T.wrap`, `T.checked`, `T.saturating` | what a result outside the type does: wraps (floats: goes to an infinity), raises `OverflowError`, or stays at the end of the type | the 6 `checked_*`, `checked_cast`, the 2 `saturating_*` |
| `classes` (of `is_`) | `T.nan`, `T.inf`, `T.normal`, `T.subnormal`, `T.zero`, their signed halves, `T.finite`, `T.negative`, `T.positive`, joined with `\|`, `&` and `~` | the IEEE 754 classes a value may be in | `isnan`, `isinf`, `isfinite` |
| `upper`, `inverse`, `scaled`, `shifted` | a `bool` | the complement of an integral, its inverse in the last operand, the function times its exponential scale, the polynomial on [0, 1] | `gammaincc`, `gammaincinv`, `gammainccinv` and the like; `i0e`, `airye`; `sh_legendre` |
| `kind` (of `chebyshev`) | `T.first`, `T.second`, `T.third`, `T.fourth`, and SciPy's 2 rescaled kinds | which Chebyshev family | `chebyt`, `chebyu`, `chebyc`, `chebys`, the `_v` and `_w` names |

**The classes.** IEEE 754 names 10 classes of a float: signaling NaN, quiet NaN, and negative and positive infinity, normal, subnormal and zero. `T.Class` is a flag with one bit for each, and the short names are unions of them: `T.nan` both NaNs, `T.inf` both infinities, `T.finite` the 6 finite classes, `T.negative` the 4 negative ones. A test reads the bits of the value and never its arithmetic, so it is exact on a device that reads a subnormal as zero (the Apple GPU): the magnitude bits of a float, read as an unsigned integer, put the classes in order (zero, subnormal, normal, infinity, signaling NaN, quiet NaN), so any union of neighbors is one or 2 integer comparisons, and `T.nan` alone stays the single `x != x`. An integer is zero or normal. A complex value is a NaN when a part is and no part is infinite, infinite when a part is, zero when both are, and otherwise takes the class of its larger part; a signed class of a complex value is refused by name.

### Steps {#surface-steps}

Each step ends with its cells in the math table and the whole gate (`krn-fast`, the hardware suite on the Mac and on a card, the census, the text gate).

*State of the gates, 2026-11-17, for S1 (a, b) and S2 as built* (`tmp/study-2026-11-17/gates-final/`, `tmp/study-2026-11-17/card/`). `krn-fast` exits 0 and the manifest matches. The Mac's hardware suite: 7,361 passed, 306 skipped, none failed. `krn-test`: 230 passed. The census has 16,575 cells (the 21 directed names left it and `add`, `sub`, `mul` and `is_` joined) and no cell went from lowered to refused. The text gate: no example's outcome changed; 3 examples differ in line numbers only, and 2 (217 and 221, the pi-scaled functions) in their CPU text, which is the new `sinpi` and `cospi` rows. The RTX 4090 host: the math tests give 5,541 passed and 1 failed, the `bf16` signaling NaN on `avx2` that #tower-table records. The RTX 5080 was not run in this round.

#### [~] S1. A mode is an argument: `rounding` {#surface-rounding}
**Do.** (a) The mechanism: an operation names a parameter that capture reads as a constant and the row each value selects (`selects` in `_internals/operation.py`, read in `expand_operation`); a value that is no constant of the parameter's type is a capture error that names the parameter. (b) `add`, `sub`, `mul`, `div`, `fma`, `recip` and `sqrt` take `rounding`; the 21 directed names leave the public list and stay as the rows the modes select. (c) `T.ra`; `round(x, rounding)`; `x.to(T, T.ra)`; `rint`, `nearbyint`, `round_away`, `lrint`, `llrint`, `lround` and `llround` leave. (d) Examples, tests, the CUDA table's spellings and the site follow. **Check.** The cells of the 7 functions in each mode hold the bounds their separate names hold today (0 units against exact fractions); no example text changes other than the spelling; a mode that is no constant is refused by name.

*Built 2026-11-17: (a) and (b), and the examples and tests of (d).*
- *The mechanism.* `selects(parameter, rows, default=)` and `selects_by(parameter, kind, row, constants)` in `_internals/operation.py` attach a `Selection` to an operation's table. `Capture.selected`, called first in `call_operation`, reads the argument written after the operation's own operands or by keyword, evaluates it as a constant of `krn.types`, and continues with the operation that value selects and the call without the mode; the default keeps the operation itself. The function an operation is keeps its operands only: the typed call with the mode is its form (`Rounded`, `RoundedQuotient`, `Fused`, `Classified` in `_internals/forms.py`), so no row, table or printed text changed. A mode costs nothing in the kernel.
- *The functions.* `add`, `sub` and `mul` are new (bound ℂ; `x + y` and the like, with rows for complex operands), and `div`, `fma`, `recip` and `sqrt` take `rounding`. The 21 directed operations moved to `math/rounded.py` and left `math.__all__` and the manifest: `math.add(a, b, T.rd)` is the only spelling. `krn.math` has 396 public names, from 413.
- *Measured.* On the Apple GPU and the CPU, each of the 7 functions in each of the 4 modes over 600 seeded `f32` pairs equals the exact fraction placed on the grid, with 0 wrong; `f16` likewise; `math.add(a, b, a[i])` is refused with "`add` reads `rounding` when the kernel is captured, so it is a constant of krn.types (Rounding)" (`tmp/study-2026-11-17/surface/probe3.py`). In the math table a mode is a cell of its own under the name it had (`add_rd` is `math.add(x, y, T.rd)`), so its bound and its history carry over, and `add`, `sub` and `mul` have cells in every type: 0 units for the integers, which wrap, and at most 1.2 for a complex product.
- *Built later the same day, (c) in part.* `T.ra` (ties away from zero) is the fifth mode. `math.round(x, rounding)` selects `floor`, `ceil`, `trunc` and `round_away` for `T.rd`, `T.ru`, `T.rz` and `T.ra`, and is half to even without one; its typed call is the form `Wholed`. `x.to(T.i32, T.ra)` converts a float to an integer with ties away, and `T.ra` on a conversion to a float is refused by name. A mode a function has no row for (`add(x, y, T.ra)`) is a capture error. All 5 modes equal NumPy on the Apple GPU and the CPU.
- *Not built.* Of (c): the names `round(x, rounding)` replaces (`rint`, `nearbyint`, `round_away`, `lrint` and the rest) are still public. Of (d): the generator of the CUDA table and the site still print the old spellings. A refusal inside a directed mode names the row (`add_rd takes a: F bound to fp`), and should name the call the user wrote.

#### [~] S2. `is_` and the classes {#surface-classes}
**Do.** `T.Class` and its names; `math.is_(x, classes)` and the method `x.is_(classes)` for scalars, tiles and tensors of ℝ, ℤ and ℂ, lowered from the bits as above; `isnan`, `isinf` and `isfinite` leave. Then `x in classes` in a kernel and on a host scalar. **Check.** Every class and every union of 2 against NumPy's bit patterns over each float type, with all 10 classes among the operands, on every device, the Apple GPU's subnormals included.

*Built 2026-11-17: the classes, the function and the method.*
- *The classes* (`types/classes.py`): the flag `T.Class` with IEEE 754's 10 members, and `T.nan`, `T.inf`, `T.normal`, `T.subnormal`, `T.zero`, `T.finite`, `T.negative`, `T.positive`, `T.signaling` and `T.quiet`.
- *The test* (`math/classified.py`). `math.is_(x, classes)` selects one operation whatever the flag, which builds the IR from the bits: the magnitude axis when the classes ask the same of both signs, the signed axis otherwise, one comparison or 2 for each run of neighbors (`T.finite` is an AND and a comparison). An integer compares with zero. A complex value takes the larger of its parts' magnitudes, or infinity when a part is infinite, and a signed class of one is refused by name. `x.is_(classes)` is the same call on a scalar and on a tile (`Capture.method_is_`: the name ends in an underscore and updates nothing, so it is read before the in-place forms).
- *Measured.* 67 tests (each class, each pair of classes, and 12 named unions, meets and complements) over 424 bit patterns that hold every class of both signs, in `f16`, `bf16` and `f32` on the Apple GPU and the CPU and in `f64` on the CPU, and the same tests over the ends of 5 integer types: 0 wrong (`tmp/study-2026-11-17/surface/probe2.py`). The Apple GPU reports a subnormal as a subnormal. Complex: 6 classes over the 100 pairs of 10 parts, 0 wrong (`probe5.py`). In the math table `is_nan`, `is_inf`, `is_finite`, `is_normal`, `is_subnormal`, `is_zero`, `is_negative` and `is_positive` are cells in every type on 4 targets: all exact. `tests/integration/test_math_classes.py` holds the 67 tests of each float type, the integers, the complex pairs with an infinity and a NaN, the spellings, an operand with an effect, and 10 calls that must be refused by name.
- *Reviewed, 2026-11-17* (an independent read-only pass, `tmp/study-2026-11-17/surface/review-findings-6.md`). The interval arithmetic held: all 1,024 flags against an independent classifier on both sides of every boundary of the 4 float types, the mirrored negative axis, the empty and the full flag, and the quiet bit of `bf16`. 9 findings were about the call and are fixed, each with a case in `tests/integration/test_math_classes.py`: an operand with an effect was read twice (`is_` of an atomic add: held in a temporary now); a mode bound from another notebook cell did not reach a capture's key (bound enum values are in `bound_closure` now); a selector such as `nan | T.inf` read an imported name that a local shadowed; `add(a, b, T.ru, extra)` and `add(a, b, T.ru, rounding=T.rd)` dropped an argument and compiled; `add(x=a, y=b, rounding=T.ru)` failed because the selected row names its operands otherwise (operands are bound by the public names and forwarded by position now); a literal operand and the sub-byte integers were refused (a literal folds at capture); `T.Rounding("blah")` escaped as a `ValueError`; and `math.is_` had no way out for the compatibility report. 2 are not built and are listed below: the whole-tensor form and the method on the host scalar type.
- *Not built.* `isnan`, `isinf` and `isfinite` are still public and still what 80 files of krn, its tests and its examples call (326 uses): replacing them changes the IR of every body that tests a NaN, so it is a round of its own with the text gate. `is_` on a whole tensor (as for every function of `krn.math` today), `x in classes`, and the method on a host scalar, which is declared for the checkers (`Scalar.is_`) and computes only in a kernel.

#### [ ] S3. `overflow`, and types out of names {#surface-overflow}
**Do.** `overflow` on `add`, `sub`, `mul`, `neg`, `abs`, `shl` and on `x.to`; the `checked_*` and `saturating_*` names leave. `bswap`, `mulhi`, `mul24`, `hadd`, `sad`, `dp2a`, `funnelshift` and `bitcast` read the type from their operands; the names with a type in them leave. `gelu`, `silu`, `sigmoid` and `softplus` of a half type are the rows of the plain name. **Check.** As S1.

#### [~] S4. Integers into the float functions {#surface-integers}
**Do.** Rule 5 in capture, with the conversion in the route and the warning for 64-bit integers. **Check.** The 217 real-only functions and the 49 of ℂ and ℝ gain their integer cells; each is measured against the reference at the exact integer; the cells Metal cannot hold are refused by name.

**Owner, 2026-11-17 (evening), on the rule.** "The implicit conversion inside kernels from int to float must have a more considerate rule... I think type intx should try to convert to fpx and if it doesn't fit, then to fp2x if it exists. Otherwise error." Asked which reading to build, the owner chose: the result is always the float of the integer's own width (`i16` to `f16`, `i32` to `f32`, `i64` to `f64`, and `f16` for the integers of 8 bits and fewer, which have no float of their width that computes), and the cast is checked for each value: one that the float does not hold exactly raises `OverflowError`. The wider float is asked for with `x.to(T.f64)`. So `sin` of an `i32` compiles on the Apple GPU and has one result type on every device. *This replaces the table of the paragraph below* (`FLOAT_OF`): `u1`, `i8`, `u8`, `i16`, `u16` to `f16`; `i32`, `u32` to `f32`; `i64`, `u64` to `f64`; the check runs wherever the float has fewer significant bits than the integer has value bits ("i32 value is not held exactly by f32" at 2**24 + 1). Measured on the first functions: `sin` and `sqrt` of `i8`, `i16`, `i32`, `u32` within half a unit on the Apple GPU and the CPU, and of `i64` on the CPU.

*Built 2026-11-17 (a lane, merged; `tmp/study-2026-11-17/lanes/wave3-lane7.patch`).* In `expand_operation`, before the half precision route, `Capture.float_arguments` converts the integer operands of a call that the bound of its type parameter would refuse: `u1`, `i8` and `u8` to `f16`, `i16` and `u16` to `f32`, the 32-bit and 64-bit integers to `f64` (`FLOAT_OF` in `compiler/dtypes.py`). A 64-bit value that `f64` does not hold exactly raises `OverflowError` in the kernel (`2**53 + 1`: "i64 value is not held exactly by f64"). A device without the float refuses by name: "`sin` of the i32 operand computes in f64, and apple_m4 has no f64; convert the operand with `x.to(T.f32)`". The route says "converted i32 to f64". A function with an integer row (`abs`, `floor`, `add`) is untouched, several integers in one call take the widest float of the rule, and a call that mixes a float of one type with an integer keeps its refusal. *Not built:* the typed forms still give `math.sqrt` of an `i32` the type `i32` and reject integers in `atan2` and `pow`, so the checkers do not see what capture does; the forms need an integer overload that returns the float of the rule.


#### [ ] S5. One name a function {#surface-names}
**Do.** The owner chooses between the NumPy long names and the array API short ones (`arccos` or `acos`), and whether the SciPy second names stay (`eval_legendre`). Then the other names leave. **Check.** The manifest lists one name a function.

#### [ ] S6. Special functions with arguments, and over ℂ {#surface-special}
**Do.** `upper`, `inverse`, `scaled`, `shifted` and `kind`; then the complex cells of the functions SciPy defines over ℂ (`gamma`, `loggamma`, `digamma`, `erf` and its family, the Bessel functions, `airy`, `hyp2f1`, `lambertw`, `wrightomega`), each against mpmath. **Check.** As S4.

#### [ ] S7. No environment variables {#surface-configure}
**Do.** `Settings` no longer reads `KRN_TARGET`, `KRN_CACHE_DIR` or the `KRN_DEBUG_` group, and the messages that name `KRN_DEBUG_KEEP=source` name `krn.configure(debug.keep=...)`. The 3 tools that start a child (`release/verify.py`, `repeats/runs.py`, `reproduce.py`) start it through a launcher that configures krn and then runs the script. The tests select hardware, a backend, a mirror and a release with pytest options, and the 5 test variables leave `conftest.py` and the 4 `krn-hardware` tasks of `mb.toml`. **Check.** `rg KRN_ src tests` finds no variable; every gate runs as before, and a release verification still runs a user's script on a named target.

#### [ ] S8. `f128` through NVIDIA's compiler {#surface-f128}
**Do.** Waits on the owner's word that a generated C++ unit of forwarding lines is allowed. Then: the unit generated from the names of `crt/device_fp128_functions.h`, compiled by NVRTC with `--device-float128` through cuda-python to LTO IR, linked by nvJitLink into the kernel; the type, its literals, and host arrays through NumPy QuadDType; rows for the 46 functions on compute capability 10.0 and later. **Check.** #tower-f128's: each function against mpmath at 50 digits on the RTX 5080.

#### [ ] S9. Over a vector {#surface-vectors}
**Do.** F of the set: which module owns each function, then the same table for them. **Check.** Written when A to E are measured.

#### [ ] S10. In the type, and faster in a narrower one {#surface-in-type}
**Owner, 2026-11-17 (later).** "I wanna know also if all functions are processed internally completely in the type of input and output. We need to see speedups proportional to the lower precision in all cases, ok? Measure all that for each of these functions."

*Measured 2026-11-17 on the Mac, every float function in `f16`, `bf16`, `f32` and `f64` on the Apple GPU and the CPU* (`tmp/study-2026-11-17/precision/speed_by_type.py`; 2,856 rows in `speed-mac.jsonl`; the machine was otherwise idle). For each cell: the float types among the kernel's locals that are wider than the operand's, the compiler's remark on the route, and the time an element of the best of 3 launches, sized so a launch takes about a fifth of a second.
- *In the type: `f32` and `f64` yes, half precision mostly no.* No `f32` or `f64` kernel holds a wider float. Of the 314 float functions, 215 compute an `f16` operand in `f32` on the Apple GPU and round once (216 for `bf16`), and 175 on the CPU. That is #tower-half's rule, chosen for exactness: 99 functions on the GPU and 139 on the CPU compute a half in its own type.
- *Speed is not proportional to the precision anywhere.* Proportional would be 2 times from `f32` to `f16` and from `f64` to `f32`. Measured, as the time of the wider type over the time of the narrower:

| Device | Pair | All functions, median | Narrower is faster in | Functions whose own work sets the time (above 20 ns an element), median |
|---|---|---|---|---|
| Apple GPU | `f32` over `f16` | 1.32 | 263 of 314 | 1.01 (22 functions, all through `f32`) |
| CPU | `f32` over `f16` | 1.12 | 166 of 314 | 0.97 (75 functions through `f32`) |
| CPU | `f64` over `f32` | 1.16 | 196 of 314 | 1.09 (76 functions) |

- *What the numbers say.* The gain of `f16` on the GPU is the same 1.3 for the 99 functions in the type and the 215 through `f32`, so it comes from moving half the bytes, not from the arithmetic: most functions cost about 1 ns an element, which is the launch and its memory, and a launch here takes NumPy arrays. Where the function's own work dominates, a half through `f32` gains nothing, as expected, and on the CPU `f64` costs 9 percent more than `f32`, since the CPU rows are scalar code that a narrower type does not make wider.
- *Outliers worth a look:* `mul` toward plus infinity in `f64` on the CPU is 21 times its `f32` time (the composed wide row), `hyperu` in `f16` is 3 times slower than in `f32` on the CPU, and `erfcx` in `f16` is 1.4 times slower than in `f32` on the GPU.

*Built, 2026-11-17 (night), the first of (b)* (#tower-groups). `sqrt`, `exp`, `exp2`, `log`, `log2`, `sin`, `cos` and `tanh` lower an `f16` operand to the device's own half function on the Apple GPU, at 0.48 to 0.49 units. A body that reaches only such rows computes in `f16` itself, so 35 more cells of the Apple GPU are in the type, with the error their `f32` cells have in units (1.3 to 5 for most) where the `f32` route gave 0.5. Their speed in the type is not measured yet. The polynomial block (`polyval`, `chebval`) is written out as the body's own arithmetic, so it never widens a half precision body.

**Do.** (a) A throughput measurement that leaves out the launch: device arrays in, device arrays out, many elements, per type, as a column of the math table. (b) True half rows where the device computes halves (Metal's `half` functions on the GPU, the FP16 instructions on the CPU), each measured for speed and for the error it costs against the `f32` route, so the choice between exact and fast is made function by function with both numbers. (c) Vector code on the CPU, whose width doubles as the type halves. **Check.** For each function and device the table shows time and error in every type, and a narrower type is never slower.

#### [ ] S11. Complex values of narrow parts: `c32`, `c16`, `c8` {#surface-narrow-complex}
**Owner, 2026-11-17 (later).** "Can we build native c32, c16, c8?"

**Do.** `c32` is 2 `f16` parts, `c16` 2 parts of an 8-bit float and `c8` 2 parts of a 4-bit float. (a) `c32` first: the type, its literals, host arrays as a pair of `float16` (NumPy has no such complex type), and arithmetic and the functions of `complex_rows` in the parts' own type where the device computes halves, else through `c64` with each part rounded once (#tower-half's rule, by part). (b) `c16` and `c8` as storage types that compute through a wider complex type, as their real parts do. **Check.** The complex cells of the math table in each new type, each part within its bound against mpmath, on every device that has the part type.

#### [ ] S12. Numbers with a scale, and rationals {#surface-scaled}
**Owner, 2026-11-17 (later).** "I also want to know if we could build a few fraction types to represent rationals and make tensor type for this too. This could work similarly to a quantized integer tensor, so we could have a number and a scale but the scale could be for a single value, a row, a tile, etc. Is there a default name for this or could we make this supported somehow?"

The names that exist: *fixed point* (the Q format: an integer whose power-of-two scale is part of the type), a *scaled* or *quantized integer* (an integer with a stored scale and perhaps an offset, for a tensor or for each row or channel), *block floating point* (one exponent shared by a block, which `krn.quantization` already has as the MX and NVFP4 formats, `QTile` and `QMatrix`), and a *rational* (a numerator and a denominator, exact, reduced by a GCD after each operation).

**Do.** (a) One element type for an integer with a scale, whose scale is held for a value, a row, a tile or the whole tensor, built on the block-scaled storage `krn.quantization` has; arithmetic that carries the scale; conversion to and from the floats with a rounding mode (S1). (b) A rational of 2 integers of one type, with `add`, `sub`, `mul`, `div` and comparison exact until a part overflows, which `overflow` (S3) decides. (c) Their cells in the math table: exact against Python's `Fraction`. **Check.** Each operation equals the `Fraction` result placed in the type, on every device.

#### [~] S13. Each function against the libraries people use {#surface-compare}
**Owner, 2026-11-17 (afternoon).** "We need also to compare the performance and precision of each of our functions against all traditional implementations, like cupy, scipy, MLX, torch, etc. comparing both speed and precision on a given hardware."

**Do.** For every function, type and device: krn's kernel and the same function of each library that has it on that hardware, over the operands of the math table, with the error of each against the table's reference and the time an element by one clock. On the Mac: NumPy and SciPy on the CPU, torch on the CPU and on the Apple GPU, and MLX on the Apple GPU. On an NVIDIA host: NumPy and SciPy on the CPU, CuPy and torch on the card. The table of #tower-table gains the columns, and a function where krn is slower or less exact than a library on the same device is a finding with its number. **Check.** Each cell of the table shows, for each library that has the function, its error and its time beside krn's.

**Owner, 2026-11-17 (later), on how to build it.** "We should build it just like the other examples benchmark and leader board we already have. It is the same thing more or less." So this step is built on the benchmark of the examples (`examples/kernelbench`, the `kbench` harness and its one clock, the leaderboard under `docs/benchmarks` and on the site): a case for each function with a krn row and a row for each library, the reference and the operands in the case's common file, and the functions on the same leaderboard as the examples, with error beside time. The script below is a first look at the numbers, and is replaced by those cases.

*Started 2026-11-17.* `tmp/study-2026-11-17/compare/compare_libraries.py` measures krn on each device against NumPy, SciPy and torch (CPU and Apple GPU) for the functions of one result whose operands all take the type, in `f32` and `f64`: the error over the table's sample against the table's reference, and the best of 3 calls over 262,144 elements. *Not built:* MLX and CuPy, which the `krn` environment does not hold (they are a dependency to add in `mb.toml`, with torch on the card host, which has only NumPy and SciPy today); functions of several results or of a fixed operand; the half types; and a launch of krn over device arrays, without which krn's time on a device with its own memory includes a transfer that torch's does not.

*Built 2026-11-17 (night): the first case, `examples/kernelbench/E1_exp`.* The folder has the shape of every other case: `common.toml` (inputs, sizes, tolerance, work), `common.py` (the float64 reference) and one file a language: `_krn.py`, `_numpy.py`, `_torch.py`, `_mlx.py`, `_jax.py`, `_cupy.py`. No dependency was missing: the environments `bench-metal` (the Mac: torch, MLX, JAX) and `bench` (CUDA: torch, JAX, CuPy) already hold the libraries, so nothing is added to the `krn` environment. A record of the harness holds the time (`median_ns`) and the largest error in units (`max_ulp`) of each language, so the leaderboard shows both. Run on the Mac with `mb run --env bench-metal sh -c "cd krn/krn.py && pytest examples/kernelbench -k E1_exp --bench-json <dir> --bench-size mid"`. *The first board, 17 cases (`E1_exp` and 16 a lane wrote), 4,194,304 `f32` elements, the Mac otherwise idle* (`tmp/bench/m4pro-20261117T*.json`; milliseconds, then the largest error in units of the last place; `tmp/study-2026-11-17/compare/board.py` prints it):

| Case | krn, Apple GPU | torch, Apple GPU | MLX, Apple GPU | JAX, CPU | NumPy, CPU |
|---|---|---|---|---|---|
| `exp` | 0.37 / 0.53 | 0.37 / 0.53 | 0.37 / 0.53 | 1.14 / 0.47 | 5.71 / 0.47 |
| `exp2` | 0.37 / 0.71 | 0.37 / 0.71 | none | 1.18 / 2.29 | 5.69 / 0.29 |
| `expm1` | 0.59 / 0.47 | 0.34 / 0.53 | fails, 291 units | 1.43 / 0.47 | 25.80 / 0.47 |
| `log` | 0.37 / 1.49 | 0.36 / 1.49 | 0.58 / 1.49 | 1.59 / 0.49 | 6.74 / 0.49 |
| `log2` | 0.36 / 0.95 | 0.37 / 0.95 | 0.37 / 0.95 | 1.39 / 0.90 | 6.72 / 0.31 |
| `log1p` | 0.36 / 2.25 | 0.36 / 1.25 | 0.37 / 2.25 | 1.56 / 0.48 | 7.79 / 0.48 |
| `sqrt` | 0.37 / 0.50 | 0.36 / 0.50 | 0.37 / 0.50 | 0.98 / 0.50 | 1.04 / 0.50 |
| `sin` | 0.46 / 0.29 | 0.34 / 0.29 | 0.37 / 0.29 | 6.41 / 0.29 | 6.01 / 0.31 |
| `cos` | 0.46 / 0.87 | 0.37 / 0.87 | 0.37 / 0.87 | 6.89 / 0.16 | 5.98 / 0.16 |
| `tan` | 0.47 / 1.03 | 0.37 / 1.03 | 0.35 / 1.03 | 5.38 / 0.13 | 19.85 / 0.13 |
| `asin` | 0.39 / 1.01 | 0.37 / 1.01 | 0.83 / 1.01 | 4.97 / 0.66 | 19.70 / 0.51 |
| `acos` | 0.37 / 1.33 | 0.37 / 1.33 | 0.36 / 1.33 | 4.72 / 0.52 | 27.03 / 0.44 |
| `atan` | 0.37 / 0.79 | 0.37 / 0.79 | 0.37 / 0.79 | 1.10 / 0.79 | 8.39 / 0.48 |
| `sinh` | 0.36 / 1.02 | 0.37 / 1.02 | 0.37 / 1.02 | 1.50 / 7.02 | 22.12 / 0.47 |
| `cosh` | 0.37 / 1.02 | 0.37 / 1.02 | 0.36 / 1.02 | 1.79 / 7.02 | 21.90 / 0.47 |
| `erf` | 0.61 / 0.50 | 0.36 / 0.74 | 0.38 / 5.52 | 1.07 / 1.74 | 47.55 / 0.50 |
| `floor` | 0.37 / 0 | 0.36 / 0 | 0.40 / 0 | 1.00 / 0 | 0.89 / 0 |

- *Where the device has the function, the three GPU rows are one:* 0.36 to 0.37 ms and the same error, since all three call Metal's function, and 0.37 ms for 33.5 MB is the memory's speed. An earlier look on a busy machine had krn at half of torch's speed: it was the other work, not krn. A warm launch costs 29 microseconds with device tensors (`profile_launch.py`).
- *Where krn runs its own body it is slower and more exact:* `erf` 0.61 ms against 0.36 and 0.50 units against torch's 0.74 and MLX's 5.52; `expm1` 0.59 against 0.34 and 0.47 units against 0.53 (MLX's fails the case: its `expm1` on Metal is 291 units off, a defect already fixed upstream, #upstream-libraries); `sin`, `cos` and `tan` 0.46 against 0.37, the price of the composed row for arguments above 8,192 that the three share the error of.
- *One place krn was less exact than a library:* `log1p`, 2.25 units against torch's 1.25. *Redone the same night:* the Apple row is fdlibm's log1pf in `f32` (the reduction of 1 + x read from its bits, the series of 2 atanh), within 0.55 units over 268,435,456 operands with none above 1, against 3.9 before; a tile keeps the old correction until the bits of a tile can be read. 362 cells changed on the Mac: 12 better, 2 slightly worse (`fdtrc` in `i32` and `u32`, 6 to 11 units).
- *The CPU libraries* are 3 to 130 times slower than the GPU rows on this size, and JAX's `sinh`, `cosh` and `exp2` are 2 to 7 units off.
- *12 special-function cases, `E2_*`* (a lane, the machine busy, so times are a first look; largest error in units): `gammaln` krn and torch 1.30; `digamma` krn 1.13, torch 3.83; `erfinv` krn 0.66, MLX 1.34, torch 6.15; `expit` krn 0.46, the others 0.71; `i0` krn 4.07, torch 1.93; `i1` krn 1.50, torch 2.41; `j0` and `j1` krn equal to torch (4.48 and 9.31); `gamma` krn 1.26, JAX 7.74 (torch and MLX have none). MLX has only `erfinv` and `expit` of the 12, JAX no `j0` or `j1`. krn's own bodies are 2 to 19 times slower than torch's on these (`i0` 15.6 ms against 0.83, `erfc` 4.0 against 0.60, `erfinv` 7.1 against 0.86), which is where speed work on the special functions starts. torch's `ndtr` on the Apple GPU fails its case in the tail (3e-8 absolute), and the lane noted that the harness's `max_ulp` measures small values at the spacing of the reference's RMS, so a tail's relative error does not show in it.
- *To try on an idle machine:* `sin`, `cos` and `tan` choose between the device's function and the composed row with a select, so every element pays for both; as a branch only the arguments above 8,192 would pay, which should close the 0.46 against 0.37 ms. The same for `erf` and `expm1`, whose bodies have a cheap region and a costly one.
- *Open:* the harness marks krn's CPU row as failed ("ran on cpu, expected gpu"), its rule for a GPU case, so krn's CPU has no row yet; CuPy is written in each case and not run (no CUDA here); the other sizes, the half and double types, the special functions (SciPy, `torch.special`, `jax.scipy.special`, `cupyx.scipy.special`), and the page of the leaderboard.

### Decisions {#surface-decisions}

**Answered by the owner, 2026-11-17 (last):** "Numpy short names, scipy first names. Integer casts may fail if they are outside the cast range. If input is half, we use the devices own half functions. The internals should not cast up silently." So:
- *Names (S5).* NumPy's short names stay (`acos`, `asin`, `atan2`) and the long ones leave (`arccos`). Of a pair of SciPy's names the first stays: read here as `legendre`, `chebyt`, `gammaln`, with `eval_legendre` and the like leaving; the owner is asked to confirm that reading before any name is removed.
- *Integers (rule 5, S4).* An integer operand of a float function converts to the float type, and the conversion is checked: a value the float does not hold exactly raises, as `checked_cast` does, instead of rounding with a warning.
- *Half precision (S10, and #tower-half).* A half operand is computed by the device's own half functions. Nothing widens inside: the route through `f32` that 215 functions take on the Apple GPU today leaves, and a function with no half form on a device is a compile error that names it, with `x.to(T.f32)` as the way out. This replaces #tower-half's rule. It is the next step to build: each function's half row per device (Metal's `half` functions, the half instructions of each NVIDIA architecture, FP16 on the CPU), each measured for error and speed in the math table, and the 1,226 cells that lower through `f32` today either get a half row or refuse by name.


**Answered by the owner, 2026-11-17 (later):** "We can ignore f128 for now" (S8 is set aside; #tower-f128 keeps the probe). "Can we build native c32, c16, c8?" (S11). "The rest is good to do": the recommendations stand, so an integer whose float the target lacks is a compile error, the half precision choice is made function by function after S10 measures both, `byte_perm` reads 3 selector bits, `fmax` and `fmin` order the zeros as CUDA does, and `rsqrt(x, T.rn)` is the correctly rounded form. "You can commit in the end. The reformatting is fine, ignore": the 73 reformatted files and the vendored trees stay as they are.


Waiting on the owner:
1. The names of S5: NumPy's long names or the array API's short ones, and whether SciPy's second names stay.
2. S8: whether generated forwarding lines of C++ are allowed for `f128`.
3. Rule 5 for an `i32` on Metal: the compile error written above, or `f32` with a `PrecisionWarning`.
4. Whether `floor`, `ceil` and `trunc` stay beside `round(x, rounding)`. This page keeps them: every language has them.
5. Half precision (S10): keep the exact route through `f32`, which gains no speed where the function's own work sets the time, or take a device's own half functions where they are faster and accept their error. S10 measures both before the choice.
7. *Edge values where SciPy and the limit disagree* (found 2026-11-18 by the edge-value lanes, #tower-groups; krn keeps its present value until decided, and each is a handful of disputed cells): `gegenbauer(0, 0, x)` is 1 by the limit and 0 in SciPy and mpmath; `hyp1f1(a, 0, x)` is +infinity in SciPy and 1 at x = 0 in mpmath, and krn gives NaN; `hyp2f1(a, b, 0, 0)` is 1 in SciPy and undefined in mpmath; `hyperu(0, b, 0)` with b of 2 or more is +infinity in both and 1 by the limit; `ellipkinc(-2, 1)` is +infinity in SciPy and -infinity by oddness; `zeta(1, NaN)` is +infinity in SciPy; `airye` below zero returns the unscaled Ai where SciPy returns NaN; `yv` of a negative half-integer order at 0 is 0 by the limit and an infinity in SciPy. The question is one rule for all: SciPy's value always, or the limit where SciPy's is a known quirk.
8. *`bitwise_count` of a negative integer.* It is a second name of `popc` and counts the bits of the two's complement pattern (`-15` in `i8` has 5), where NumPy's `bitwise_count` counts the bits of the absolute value (4). By the naming rule the NumPy name would take NumPy's meaning; then the two names are two functions, or the NumPy name leaves.
6. Those of the number tower that are still open (#tower-decisions): `krn.fast` beyond `f32`, the parts of a `c32`, `byte_perm`'s fourth selector bit, the order of the zeros in `fmax`, a correctly rounded `rsqrt` (which S1 can offer as `rsqrt(x, T.rn)`).
