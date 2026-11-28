## [ ] The number tower: every function over ℕ, ℤ, ℝ and ℂ, up to 128 bits {#number-tower .research}
Depends: #scalar-number-sets #math-fast-split #fast-composed #math-semantics #ir-operation-functions
Refs: 570, 571, 572, 573, 574, 575, 576, 577, 578, type-system.md, math-fast-lang-split.md, math-semantics.md, ../00-baseline/dev-tooling.md

### How often the type set differs by hardware {#tower-census}
Measured 2026-11-16 by capturing a probe call for each of 312 operations of `krn.math` on 15 number types and 3 targets (`apple_m4`, `neon`, `sm_89`): 4,680 cells (`domains.py` and `hardware_differs.py` in the session study).
- **291 cells differ between targets (6.2 percent).** 279 have one cause: Metal has no 64-bit float, so 272 `f64` cells and 7 `c128` cells are refused on `apple_m4` (one of them, `exp10`, on `neon` as well). The other 12 are the half precision rows of 6 functions (`div`, `fma`, `isfinite`, `isnan`, `recip`, `rsqrt`).
- **The larger gap is the same on every target.** 3,581 cells are refused everywhere: 2,461 are an integer operand of a float function, 610 a complex operand, 448 a half precision operand, and 62 a float operand of an integer function. 203 float functions take `f32` and no half precision type. Only 7 functions take a complex operand (`abs`, `absolute`, `fabs`, `nearbyint`, `rint`, `round`, `where`), and no device a Mac reaches lowers a complex value at all (example 212 shows the refusal). 42 functions take integers. The 18 directed rounding functions take `f32` only.

### The CUDA Math API, read against `krn.math` {#tower-cuda-math}
Version 13.5 [570], its 14 groups. Names were compared by a script (`cuda_math_diff.py`); the half, bfloat16 and FP8, FP6, FP4 groups were not read function by function.
- *Double and single functions* (89 names): `krn.math` has 78. Missing: `fdim`, `scalbln`, `sincospi`, `rcbrt`, `rhypot`, and the 6 norms (`norm`, `norm3d`, `norm4d`, `rnorm`, `rnorm3d`, `rnorm4d`).
- *Single and double intrinsics* (61 and 28 names): the directed rounding family. krn has `add`, `mul`, `div`, `fma`, `sqrt` and `recip` in `_rd`, `_ru` and `_rz` for `f32`. Missing: `sub` in the 3 modes, all of it in `f64` (21 native rows on NVIDIA for the taking: 7 operations in 3 modes), and the paired forms (`__fadd2_rd`).
- *Integer intrinsics* (32 names): 19 have the same name in krn, and the 4 `ll` forms are the same krn name on a 64-bit operand (`clz`, `ffs`, `popc` and `brev` take every width). `rhadd` and `urhadd` are krn's `avg`, which rounds half up. Missing, 7 names: `fns`, the 3 byte swaps, the 3-operand `sad` and `usad`, and `umul24`.

### Two things, kept apart {#tower-form}
Owner, 2026-11-16 (later): "We need to separate 2 things. All krn.math functions should try to accept C, R, Z, N, but if a specific type like float 64 is needed and no conversion is possible we just raise an error in apple. Consider if this kind of design makes sense, so we could just type most math functions with C or R and be fine with it, each proper type going to the fastest and most precise lowering possible, and we should build a proper table explaining what happens to each, measuring ulp error, % error, flops, nummtokens, and so on, so we can build a section of the tests just on math that automatically tries all functions against a good oracle in our benchmark and leaderboard way." And: "We work on krn.fast later."

### Software number types: not now {#tower-software}
Owner: "I need more details on 1. Consider what pythonic libraries might exist for this and if we need to complicate things so much."

### Steps {#tower-steps}
Each step ends with the records of #tower-table for the cells it adds, on the Mac and on one card.

#### [~] T1. The bound and the route {#tower-routes}
**Do.** (a) The sets as bounds hold krn's number types only (decision 1), and the forms keep the literal. (b) Every public function takes its bound from the table above. (c) A row carries its route as a value, so `explain()`, the warning and the generated table read one field. (d) The census (`domains.py`) moves under `_internals` and prints every cell. **Check.** The census before and after is equal, both checkers' totals do not rise, and the texts of the 192 working examples are unchanged.

#### [~] T2. Half precision through `f32` {#tower-half}
**Do.** One family rule gives the 203 float functions their `f16` and `bf16` rows by route 3. **Check.** The largest error in units of the last place against mpmath, over every one of the 65,536 operands of a function of one operand and a seeded grid for 2 operands.

#### [x] T3. Complex by parts {#tower-complex}
**Do.** (a) The pass that splits a complex value, so `c64` runs on Metal, the CPU and NVVM, and `c128` where the device has `f64`. (b) Arithmetic by NumPy's rules (owner: fine): `+ - *` by the formulas, `/` by Smith's method [574], `abs` by `hypot`. (c) NumPy's complex function set, about 35 names: `exp`, `expm1`, `log`, `log1p`, `log2`, `log10`, `sqrt`, `pow`, the 6 circular and 6 hyperbolic functions and inverses (Kahan's branch cuts [575]), `angle`, `real`, `imag`, `conj`, `sign`, `reciprocal`, `square`, the 3 predicates. **Check.** Each against NumPy and mpmath over a grid that holds both sides of every branch cut, signed zeros, infinities and NaN.

#### [x] T4. The CUDA Math API, closed {#tower-cuda-close}
**Do.** The 11 missing functions, the 7 missing integer names, `sub` and the `f64` rows of the directed rounding family, and one conversion with a rounding mode in place of the 62 cast intrinsics, spelled `x.to(T.i32, T.rd)` with `T.rn`, `T.rd`, `T.ru`, `T.rz` (owner: fine). Each is a portable name in `krn.math` with the NVIDIA row native and a body elsewhere; a name with no general meaning goes to `krn.lang.nv`. **Check.** A table generated from the manual's 14 groups in which every entry names its krn spelling or the reason it has none.

#### [~] T5. The math table and its tests {#tower-table}
The owner's table, generated, never written by hand. One record for each cell of function, type and target:
- *route* and, for a refusal, its reason;
- *error*: the largest, the 99th percentile and the median in units of the last place, and the largest relative error in percent, against mpmath at twice the type's precision, over the edges (signed zeros, infinities, NaN, subnormals, the ends of the domain) and a seeded sample;
- *work*: the count of floating point and of integer operations in the lowered kernel for one element (the static count the warning already prints), and the measured elements a second by the bench harness's host clock;
- *size*: the tokens of the function's own krn source, by the 2 tokenizers of `krn-tokens`, and the first-launch compile time.

#### [~] T5b. The table in parts: groups, and the graph of what depends on what {#tower-groups}
**Owner, 2026-11-17 (night).** "Lets try to do in parts then, separating the benchmark in groups and the graph of dependencies so we don't retry and retest things unnecessarily. Let's try to analyze how we can make this process better and more efficient, starting by the device native functions probably."

#### [~] T6. `f128` where a device has it {#tower-f128}
**Do.** (a) Probe `sm_120a`: does NVVM take `fp128`, and what do the 46 functions cost. (b) If it does: the type, its literals, host arrays through NumPy QuadDType, and the 46 native rows. Everything else refuses `f128` by name. **Check.** Against mpmath at 50 digits. If the probe fails, `f128` leaves the milestone and this item records why.

#### [ ] T7. Host numbers on NumPy {#tower-host-numbers}
Owner, 2026-11-16 (evening): "We can use numpy then for the emulated python fallback, can't we? Maybe a wrapper on top of numpy? Then we stop falling back to Python?" Read as the host side of a number: today `T.f32(0.1)` is a box around the Python float 0.1, unrounded; `T.u8(300)` is accepted unchecked; and arithmetic on a box is refused with "use int(x) or float(x) for host arithmetic", which is the fall back to Python.

### The milestone {#tower-milestone}
Owner: "Consider all together so that we finalize a milestone on krn math for now at least." **krn.math 1** is T1 to T5, with T6 if its probe passes. T7 is a step of the types and the runtime, placed here because it settles the rank-0 question; it is not a condition of the milestone. It is done when every public function of `krn.math` has its bound, every cell of the table is a measured route or a named refusal on the Mac and on one card, the math tests run in the round, and the leaderboard page is generated from the lake.

### Decisions {#tower-decisions}
Answered 2026-11-16: software fallbacks are composed bodies and the wider type only, and a missing type is an error; NumPy's complex arithmetic; `x.to(T.i32, T.rd)`; `krn.fast` later; the rank parameter is `D`. Then (evening, "The rest seems right"): the sets as bounds hold krn's number types only, which T1 applies; "flops" is the static operation count for one element and the measured elements a second, and "tokens" the tokens of the function's krn source; NumPy QuadDType joins the development dependencies if T6's probe passes. The rank-0 question is answered by T7.
