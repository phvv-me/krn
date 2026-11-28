# krn.math: versions, the table, and the 30 basic functions

State of 2026-11-21, uncommitted on `math-surface`. This page says what exists, what the measurements showed, which
30 functions come first, and the order of the work. The log of each round is in [../history.md](../history.md).

## What exists

- **3 versions, one keyword.** `math.f(x, *, method=None)`. `"native"` is the device's own function of the type, what
  its vendor's compiler calls. `"precise"` is krn's exact path: a body of krn's where one measured faster than the
  native function, else the native function. `"approx"` is a faster path within 2**-11 of the value. A call that
  names none takes the fastest. A version a type lacks on a device raises `krn.errors.MethodNotImplemented`
  (a `NotImplementedError`) when the kernel is compiled, and names the versions the type has.
- **The rule for a body.** The native function, unless a body of krn's measures faster on that family of devices.
  It is checked by running the table on the tree and on a copy with the device bodies removed

## What the measurements showed

1. **On a GPU the precise version of a real float is the native function.** Every body of krn's for an f32 on a
   GPU lost to the vendor's function (3.3 to 5 times on the Apple GPU) and was removed.
2. **On a CPU krn's bodies win.** exp, log and sin of an f32 are 1.5 to 5 times faster than libm on the M4 Pro
   (76 against 117 ps, 93 against 458, 168 against 618), within 0.62 units.
3. **Only real floats have a choice.** Over the 5 functions, an integer, a complex value and a float of 8 bits or
   fewer have the precise version alone on every device; a half has a native version on a GPU and none on a CPU.
4. **approx pays in 3 places:** tanh everywhere (3 to 9 times on a CPU, 4.6 on the RTX 5080, 1.3 on the Apple

## The 30 basic functions

All 30 are in `krn.math` under the names NumPy 2.5 uses (`asin`, `acos`, `atan`, `atan2` and `pow` are NumPy's
array-API names; `rsqrt`, `sigmoid` and `erf` are not in NumPy, and SciPy has the last 2 as `expit` and `erf`).
The list is `BASIC` in `tests/integration/math/constants.py`.

## Order of the work

1. Finish the baseline of the other 25 (running on the Mac and the RTX 5080) and regenerate the site's JSON.
2. `method=` only where a function has more than one version (owner, 2026-11-21: "We don't need keywords for
   functions that don't use or don't need it"). sqrt and pow get it when their second version is built; abs,
   floor, ceil, round, trunc, fmin, fmax, atan2, hypot, erf and sigmoid keep their signatures.
3. Move the 13 functions of exp's form, 3 or 4 at a time: swap the form, run the table on both trees, keep a body
   only where it is faster, add an approximate body only where the table shows a gain within the ceiling.
4. The approximate candidates already measured: sqrt on NVIDIA; the sine on the Apple GPU (Metal's fast sine

## Tools, and what is not verified

- **Profiler.** The reader takes the device clock and the kernel's registers, threads and occupancy from krn's own
  window (`krn.profile`), never from a second CUPTI client in the same process.
- **Debugger.** Not exercised in these rounds. To verify next: `breakpoint()` inside a kernel on each device, and
  Python 3.14's attach to a running process (`python -m pdb -p <pid>`) on a measurement that is in progress.
- **The site build** fails before it renders the page, on the compatibility matrix (`astro check` reports 3
  errors in `src/lib/matrix.ts` and its test, none in `results/math.mdx`).

## After the 30: functions that are not one value to one value

A reduction (sum, mean, min, max, argmax, norm, logsumexp), a prefix (cumsum), a normalization over an axis
(softmax) and a function of a whole vector (sort, a transform) are not embarrassingly parallel: their cost is in how
threads cooperate (a warp, a block, a pass over blocks), not in one instruction. The same table applies with 3
changes: a cell is parametrized by length and axis as well as type; its floor is the cheapest launch that reads the
same elements; its versions name a strategy of cooperation. The first step is an inventory: each problem of
`examples/kernelbench` and each reduction of `krn.lib`, with the number kbench has for it today, read with the same
reader.
