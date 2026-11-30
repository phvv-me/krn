## [ ] The surface of `krn.math`: one name a function, variants as arguments, general over ℂ {#math-surface .research}

**Owner, 2026-11-17.** "We also need to extend krn.math to accept complex or real types as much as possible with type casts where needed so the functions are as general as they can be, measuring their precision throughout. Instead of making isnan, isinf, etc, can't we just have a general is_ method that we can [use] flags to check like krn.nan | krn.inf | krn.normal | krn.subnormal and even build python magic methods for eq and so on? The word is in python actually makes reference to the memory address... Can we generalize a bit further and instead of several variations of a function, make them into arguments properly, like [an] argument for the rounding format. Also, we should try to make the functions not support fp but Complex, converting to int, uint and so on as needed properly where needed, maximizing precision and speed. [...] Do we really need env vars? Can't we just set things properly via configure()? What does the fp128 in c++ lower [to]? I think we can compile using Nvidia headers, cuda-python, and c types and tools. Keep track of all bugs to send to apple, Nvidia and so on. We need to define the set of krn.math functions we must support and start with scalar to scalar functions, then going to functions applied from and to vectors and so on."

### Generic kernel contract from the exp and cos design discussion

These are design requirements for the proposed compiler interface. Earlier implementation reports below describe the dispatcher that exists today.

### Answers {#surface-answers}

- **`is` cannot be given a meaning.** Python's `is` compares identity and no class can change it, so the test is a method, `x.is_(T.nan | T.inf)`, and a function, `math.is_(x, classes)`.
- **`==` should not test a class.** `x == T.inf` would be true for minus infinity too, where `x == math.inf` is not, and `x == T.nan` would be true where IEEE says a NaN equals nothing. One spelling with 2 meanings is a trap, so the classes are not compared with `==`. What Python does let a class answer is `in`: a class is a set of values, and `x in T.nan | T.inf` reads as what it is. That spelling is offered as a second step (S2), after the method.
- **Environment variables: krn needs none of its own.** It reads 5: `KRN_TARGET`, `KRN_CACHE_DIR`, `KRN_DEBUG_KEEP`, `KRN_DEBUG_DUMP_DIR` and `KRN_DEBUG_DIAG`. Each only seeds a setting that `krn.configure()` already sets (`run.target`, `cache.dir`, `debug.keep`, `debug.dump_dir`, `debug.diagnostics`). What still leans on them is 2 of krn's own tools, which steer a child process that runs a script they did not write: `_internals/release/verify.py` (a user's script, run twice in an empty environment with `KRN_TARGET`) and `_internals/reproduce.py` (the command it prints); `_internals/repeats/runs.py` was the third, deleted unused on 2026-11-27. Those can start the child through a 3-line launcher that calls `krn.configure(...)` and then runs the script, so the variables are a convenience and not a need. The tests read 5 more: `KRN_HARDWARE`, `KRN_BACKEND`, `KRN_MIRROR`, `KRN_RELEASE` and `KRN_RELEASE_INDEX`. The variables krn reads and does not own stay: `CUDA_VISIBLE_DEVICES`, `HIP_VISIBLE_DEVICES`, `ZE_AFFINITY_MASK`, `CUDA_PATH`, `ROCM_PATH`, `HIP_PATH`, `LD_LIBRARY_PATH` and `PYTHONBREAKPOINT` belong to the vendors and to Python. Step S7 removes the 10.

### What `krn.math` holds today {#surface-inventory}

Counted from `math.__all__` and the ledger of the math table on 2026-11-17 (`/tmp/krn/inventory/inventory.py`, kept beside this study's evidence).

### The rules {#surface-rules}

1. **One function has one name.** A second name is kept only where both are standard and widely written (R4 below lists which).
2. **A variant is an argument.** Where 2 functions differ by a mode (the side a rounding goes to, what an overflow does, a class of values, a direction, a complement, a scale), there is one function and the mode is an argument that capture reads as a constant. It costs nothing at run time: capture picks the row the mode names, the same row the separate name has today.
3. **A type is not part of a name.** `bswap(x)` reads the width from `x`; `mulhi(a, b)` the width and the sign.
4. **A function takes every number type it has an honest result for.** The bound of a function is the largest of ℂ, ℝ, ℤ and ℕ that its mathematics is defined over, and each type lowers to its fastest exact route (#tower-form).

### The set {#surface-set}

The set `krn.math` must support, by the shape of the function. Scalar to scalar comes first (A to D), then functions of several results (E), then functions over the elements of a vector (F). "Today" counts names; "then" counts names after rules 1 to 3. Both columns are read by hand from the list of names and may be off by a few in a row; the manifest gives the exact count as each step lands.

### The arguments {#surface-arguments}

Each is a value of `krn.types`, read as a constant when the kernel is captured.

### Steps {#surface-steps}

Each step ends with its cells in the math table and the whole gate (`krn-fast`, the hardware suite on the Mac and on a card, the census, the text gate).

#### [~] S1. A mode is an argument: `rounding` {#surface-rounding}
**Do.** (a) The mechanism: an operation names a parameter that capture reads as a constant and the row each value selects (`selects` in `_internals/operation.py`, read in `expand_operation`); a value that is no constant of the parameter's type is a capture error that names the parameter. (b) `add`, `sub`, `mul`, `div`, `fma`, `recip` and `sqrt` take `rounding`; the 21 directed names leave the public list and stay as the rows the modes select. (c) `T.ra`; `round(x, rounding)`; `x.to(T, T.ra)`; `rint`, `nearbyint`, `round_away`, `lrint`, `llrint`, `lround` and `llround` leave. (d) Examples, tests, the CUDA table's spellings and the site follow. **Check.** The cells of the 7 functions in each mode hold the bounds their separate names hold today (0 units against exact fractions); no example text changes other than the spelling; a mode that is no constant is refused by name.

#### [~] S2. `is_` and the classes {#surface-classes}
**Do.** `T.Class` and its names; `math.is_(x, classes)` and the method `x.is_(classes)` for scalars, tiles and tensors of ℝ, ℤ and ℂ, lowered from the bits as above; `isnan`, `isinf` and `isfinite` leave. Then `x in classes` in a kernel and on a host scalar. **Check.** Every class and every union of 2 against NumPy's bit patterns over each float type, with all 10 classes among the operands, on every device, the Apple GPU's subnormals included.

#### [ ] S3. `overflow`, and types out of names {#surface-overflow}
**Do.** `overflow` on `add`, `sub`, `mul`, `neg`, `abs`, `shl` and on `x.to`; the `checked_*` and `saturating_*` names leave. `bswap`, `mulhi`, `mul24`, `hadd`, `sad`, `dp2a`, `funnelshift` and `bitcast` read the type from their operands; the names with a type in them leave. `gelu`, `silu`, `sigmoid` and `softplus` of a half type are the rows of the plain name. **Check.** As S1.

#### [~] S4. Integers into the float functions {#surface-integers}
**Do.** Rule 5 in capture, with the conversion in the route and the warning for 64-bit integers. **Check.** The 217 real-only functions and the 49 of ℂ and ℝ gain their integer cells; each is measured against the reference at the exact integer; the cells Metal cannot hold are refused by name.

#### [ ] S5. One name a function {#surface-names}
**Owner, 2026-11-18 (evening): the short names** (`acos`, `atan2`, `neg`, `shl`, `pow`); the NumPy long names leave. Whether the SciPy second names stay (`eval_legendre`) is still to ask.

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

#### [~] S11. Complex values of narrow parts: `c32`, `c16`, `c8` {#surface-narrow-complex}
**Owner, 2026-11-17 (later).** "Can we build native c32, c16, c8?"

#### [~] S12. Numbers with a scale, and rationals {#surface-scaled}
**Owner, 2026-11-17 (later).** "I also want to know if we could build a few fraction types to represent rationals and make tensor type for this too. This could work similarly to a quantized integer tensor, so we could have a number and a scale but the scale could be for a single value, a row, a tile, etc. Is there a default name for this or could we make this supported somehow?"

#### [~] S14. Forms without an intrinsic, and exact references {#surface-software-forms}
**Owner, 2026-11-18 (evening).** See Decision 12 for the words.

#### [~] S13. Each function against the libraries people use {#surface-compare}
**Owner, 2026-11-17 (afternoon).** "We need also to compare the performance and precision of each of our functions against all traditional implementations, like cupy, scipy, MLX, torch, etc. comparing both speed and precision on a given hardware."

### Decisions {#surface-decisions}

**Answered by the owner, 2026-11-17 (last):** "Numpy short names, scipy first names. Integer casts may fail if they are outside the cast range. If input is half, we use the devices own half functions. The internals should not cast up silently." So:
- *Names (S5).* NumPy's short names stay (`acos`, `asin`, `atan2`) and the long ones leave (`arccos`). Of a pair of SciPy's names the first stays: read here as `legendre`, `chebyt`, `gammaln`, with `eval_legendre` and the like leaving; the owner is asked to confirm that reading before any name is removed.
- *Integers (rule 5, S4).* An integer operand of a float function converts to the float type, and the conversion is checked: a value the float does not hold exactly raises, as `checked_cast` does, instead of rounding with a warning.

### The owner's rules of 2026-11-18 for krn.math {#math-rules-2026-11-18}

After reading how `cos` worked ("This is all very wrong"). These come before every item of the order above that
touches `krn.math`, and they replace the half tables and the table rule of the narrow floats described under State.

1. **One function a file.** "We need one function defined per file. Init is only for importing and exporting stuff."
   Each math function is `krn/math/core/<name>.py`; `krn/math/__init__.py` imports and lists.
2. **A native definition for each type on each hardware.** "It has to be native definitions. Stop using tables."
   NVIDIA's half functions are those of the CUDA Math API (`hcos`, `hexp`, ...). They are inline C++ of
   `cuda_fp16.hpp`, not libdevice functions: the half is converted to `f32`, the `f32` approx instruction runs, the
   result is converted back and a few listed inputs are patched. krn prints that same sequence. Metal has real half
   functions (`air.cos.f16`).
3. **No native function: build it from first principles in the type**, from operations that exist, for the halves
   and for the floats of 4, 6 and 8 bits, and compare the speed with a table. A type emulated on some hardware warns
   at compile time. No compile error for a half or a narrow operand: `exp` and `log` in every precision come first.
4. **`mulhi` runs in the precision of its operands or raises**; it widens today.
5. **One oracle for all precisions** in the tests (mpmath, with python-flint as a second), the conversion applied to
   its value; then each failing operation is studied and its error reduced.
6. **Names**: NVIDIA's first, then NumPy, SciPy's short ones, each unique (the 33 aliases leave). `rat` becomes
   `frac`, with unsigned parts for the `uq` types and an unsigned denominator. Short names for the narrow floats
   (proposed `f4`, `f6p`, `f6r`, `f8p`, `f8r`, not confirmed).
7. **Wanted**: `zip(x, sigma, gamma).map(voigt)` and `x.map(voigt, zip=[sigma, gamma])` in place of the loop.
8. **Working rules**: no commit without a fresh yes; no whole-suite or whole-gate run unless asked; questions are
   answered before work continues; one Haiku agent at xhigh effort rechecks each Apple report before it is filed.
