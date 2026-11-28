# The 5 functions on every type and device

`exp`, `log`, `sqrt`, `sin` and `tanh` of `krn.math`, called with no keyword, on each device of the 2 hosts,
measured 2026-11-19 on the uncommitted tree. Time is nanoseconds a value, the median of 9 launches over device
tensors after one warm-up: 67 million values a launch on the card's host (33 million for a type of 8 bytes or
more), 4.2 million on the Mac (2.1 million). On the card the small types are bound by memory, not by the function.

## Floats of 8 bits and fewer

Each reads a table of every code, built on the host when the kernel is captured: 16 bytes for a float of 4 bits, 64
for one of 6 and 256 for one of 8, each built in about a millisecond, once a process. Each cell is **time, wrong
codes of the codes that hold a number**: every code is run, and a code is wrong when its result is not the float64
value of the function clipped to the largest finite value and rounded once by ml_dtypes (the type's NaN for a NaN,
its largest value where it has none).

## The other types

Each cell is **time, error**: the largest error over 2,048 drawn operands, in units of the last place of the result
type, against mpmath at 80 digits of the value the operand holds. 0.50 is the correctly rounded result. A complex
result is measured on each part in the units of its larger part. Operands: `exp` in [-5, 5], `log` and `sqrt` in
[0.1, 50], `sin` in [-6, 6], `tanh` in [-4, 4]; integers 1 to 9; fractions with parts 1 to 49; complex parts in
[0.2, 3]. "refused" is a type whose float the device does not have: an `i64` computes in f64, and the Apple GPU has
none, so the call fails by name.

## The exact route, by keyword

`via=` names the type a call computes in, and the result is rounded once to the type the call gives without it:
`sin(x, via=T.f64)` for a real operand, `sin(z, via=T.c128)` for a complex one. On the 3 devices with f64 it gives the
correctly rounded value (0.50) for all 5 functions; the Apple GPU has no f64 and refuses the keyword by name.
Measured over 2,048 operands, error in places of f32, and the cost against the default over 4.2 million values (33
million on the card):

## Every cell: the route taken and what it was measured against

A route is kept where it was the fastest right one measured in turn on that device, inside the gate of `krn.math`
(1 per cent of the value) and inside any bound krn states for the function. "Vendor" is the device's own function.

## The sine on every type

Asked by the owner on 2026-11-20: "I wanna know for the sin function the times for each dtype and device in a table.
Then another table with the precision / error in a comparable scale." `sin` of `krn.math` with no keyword, on the 35 number types a
tensor holds. 11 more names of `krn.types` have no row: `u3`, `u5`, `u6`, `u7` and `i3` have no storage type (a
value of one exists only inside a kernel), and a packed word (`i8x4`, `u8x4`, `i16x2`, `u16x2`, `f16x2`, `bf16x2`) has
no sine: the call is refused by name. The RTX 5080 (`sm_120a`) is the one device here that computes an f128. Scripts: `/tmp/krn/five/sin_table.py`, `f128_sin_cell.py`, `sin_tables2.py`.

## Every type on the RTX 5080 (2026-11-20)

This supersedes the sine tables above for the RTX 5080. Each cell is the function called with no keyword on
operands of the type, with results stored in the same type. Operands are those whose exact result the type holds:
every value of a type of 16 bits or fewer, and 4,096 drawn ones of a wider type (floats half in [-10, 10] and half
of sizes 1e-6 to 1e3, integers half within 100 of zero and half of any size, fraction parts to 2,000, complex parts
in [-4, 4]). The records and the scripts that made them (`all_types.py` for errors, `time_types.py` for times,
`final_table.py`) are kept in `tmp/bench/every-type-rtx5080/` until the lake drive returns.
