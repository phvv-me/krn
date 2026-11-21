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

**NVIDIA RTX 4090 (`sm_89`)**

| type | exp | log | sqrt | sin | tanh |
|---|---|---|---|---|---|
| `f4e2m1` | 0.005, 0 of 16 | 0.006, 0 of 16 | 0.004, 0 of 16 | 0.005, 0 of 16 | 0.004, 0 of 16 |
| `f6e2m3` | 0.004, 0 of 64 | 0.004, 0 of 64 | 0.004, 0 of 64 | 0.004, 0 of 64 | 0.004, 0 of 64 |
| `f6e3m2` | 0.004, 0 of 64 | 0.004, 0 of 64 | 0.004, 0 of 64 | 0.004, 0 of 64 | 0.004, 0 of 64 |
| `f8e4m3fn` | 0.004, 0 of 254 | 0.004, 0 of 254 | 0.004, 0 of 254 | 0.006, 0 of 254 | 0.005, 0 of 254 |
| `f8e5m2` | 0.003, 0 of 250 | 0.004, 0 of 250 | 0.004, 0 of 250 | 0.005, 0 of 250 | 0.004, 0 of 250 |
| `f8e4m3fnuz` | 0.004, 0 of 255 | 0.004, 0 of 255 | 0.004, 0 of 255 | 0.004, 0 of 255 | 0.004, 0 of 255 |
| `f8e5m2fnuz` | 0.004, 0 of 255 | 0.004, 0 of 255 | 0.004, 0 of 255 | 0.004, 0 of 255 | 0.004, 0 of 255 |

**CPU of the card's host, 32 cores (`avx2`)**

| type | exp | log | sqrt | sin | tanh |
|---|---|---|---|---|---|
| `f4e2m1` | 0.061, 0 of 16 | 0.062, 0 of 16 | 0.063, 0 of 16 | 0.061, 0 of 16 | 0.069, 0 of 16 |
| `f6e2m3` | 0.062, 0 of 64 | 0.060, 0 of 64 | 0.059, 0 of 64 | 0.062, 0 of 64 | 0.062, 0 of 64 |
| `f6e3m2` | 0.065, 0 of 64 | 0.059, 0 of 64 | 0.063, 0 of 64 | 0.062, 0 of 64 | 0.062, 0 of 64 |
| `f8e4m3fn` | 0.064, 0 of 254 | 0.064, 0 of 254 | 0.060, 0 of 254 | 0.063, 0 of 254 | 0.063, 0 of 254 |
| `f8e5m2` | 0.059, 0 of 250 | 0.059, 0 of 250 | 0.062, 0 of 250 | 0.061, 0 of 250 | 0.060, 0 of 250 |
| `f8e4m3fnuz` | 0.059, 0 of 255 | 0.063, 0 of 255 | 0.063, 0 of 255 | 0.060, 0 of 255 | 0.064, 0 of 255 |
| `f8e5m2fnuz` | 0.061, 0 of 255 | 0.062, 0 of 255 | 0.062, 0 of 255 | 0.062, 0 of 255 | 0.063, 0 of 255 |

**Apple M4 Pro GPU (`apple_m4`)**

| type | exp | log | sqrt | sin | tanh |
|---|---|---|---|---|---|
| `f4e2m1` | 0.193, 0 of 16 | 0.221, 0 of 16 | 0.232, 0 of 16 | 0.223, 0 of 16 | 0.221, 0 of 16 |
| `f6e2m3` | 0.240, 0 of 64 | 0.221, 0 of 64 | 0.223, 0 of 64 | 0.218, 0 of 64 | 0.225, 0 of 64 |
| `f6e3m2` | 0.225, 0 of 64 | 0.225, 0 of 64 | 0.225, 0 of 64 | 0.228, 0 of 64 | 0.224, 0 of 64 |
| `f8e4m3fn` | 0.185, 0 of 254 | 0.219, 0 of 254 | 0.209, 0 of 254 | 0.139, 0 of 254 | 0.140, 0 of 254 |
| `f8e5m2` | 0.209, 0 of 250 | 0.215, 0 of 250 | 0.220, 0 of 250 | 0.217, 0 of 250 | 0.236, 0 of 250 |
| `f8e4m3fnuz` | 0.213, 0 of 255 | 0.225, 0 of 255 | 0.222, 0 of 255 | 0.231, 0 of 255 | 0.233, 0 of 255 |
| `f8e5m2fnuz` | 0.221, 0 of 255 | 0.206, 0 of 255 | 0.223, 0 of 255 | 0.215, 0 of 255 | 0.220, 0 of 255 |

**Apple M4 Pro CPU (`neon`)**

| type | exp | log | sqrt | sin | tanh |
|---|---|---|---|---|---|
| `f4e2m1` | 0.122, 0 of 16 | 0.128, 0 of 16 | 0.120, 0 of 16 | 0.128, 0 of 16 | 0.124, 0 of 16 |
| `f6e2m3` | 0.128, 0 of 64 | 0.119, 0 of 64 | 0.126, 0 of 64 | 0.125, 0 of 64 | 0.119, 0 of 64 |
| `f6e3m2` | 0.118, 0 of 64 | 0.121, 0 of 64 | 0.121, 0 of 64 | 0.121, 0 of 64 | 0.131, 0 of 64 |
| `f8e4m3fn` | 0.118, 0 of 254 | 0.120, 0 of 254 | 0.118, 0 of 254 | 0.120, 0 of 254 | 0.123, 0 of 254 |
| `f8e5m2` | 0.125, 0 of 250 | 0.120, 0 of 250 | 0.124, 0 of 250 | 0.125, 0 of 250 | 0.119, 0 of 250 |
| `f8e4m3fnuz` | 0.127, 0 of 255 | 0.122, 0 of 255 | 0.122, 0 of 255 | 0.119, 0 of 255 | 0.121, 0 of 255 |
| `f8e5m2fnuz` | 0.123, 0 of 255 | 0.122, 0 of 255 | 0.124, 0 of 255 | 0.123, 0 of 255 | 0.121, 0 of 255 |

## The other types

Each cell is **time, error**: the largest error over 2,048 drawn operands, in units of the last place of the result
type, against mpmath at 80 digits of the value the operand holds. 0.50 is the correctly rounded result. A complex
result is measured on each part in the units of its larger part. Operands: `exp` in [-5, 5], `log` and `sqrt` in
[0.1, 50], `sin` in [-6, 6], `tanh` in [-4, 4]; integers 1 to 9; fractions with parts 1 to 49; complex parts in
[0.2, 3]. "refused" is a type whose float the device does not have: an `i64` computes in f64, and the Apple GPU has
none, so the call fails by name.

The route of each type: a half takes the vendor's own function (the CUDA headers `cuda_fp16.h` and `cuda_bf16.h`
linked into the kernel on NVIDIA, Metal's function for `f16` on the Apple GPU, a branch-free f32 kernel in SIMD
lanes on a CPU) or the f32 function rounded once; an integer computes in the float of its width and a fraction in
f32; `c32` computes in `c64` and rounds once.

On a CPU an f32 takes branch-free kernels that run in SIMD lanes where libm was a call a value: `exp` in f64 lanes
(0.50 places, inside the 0.514 krn states), `log` and `tanh` in f32 lanes (0.65 and 1.12), and on an Arm CPU `sin`
with its reduction in f64 (0.51) behind a branch that sends a size past 1e15 to libm. On the M4 Pro that took `sin`
from 0.67 to 0.29 ns a value, `tanh` from 0.42 to 0.19, `log` from 0.25 to 0.18; on the AVX2 host `tanh` from 0.65
to 0.22. An integer and a fraction follow, since they compute in f32. The AVX2 host keeps libm for `sin`, where the
branch costs more than it saves.

The sine of an f32 on the 2 GPUs is krn's f32 kernel, with pi/2 taken off in 4 parts and a minimax cosine: within
1.49 places at every f32 value from 2**-2 to 2**18. On the Apple M4 GPU it takes the place of Metal's function below
2**13 (2.78 places there, and 0.155 ns a value against 0.110 in turn), with the composed body past it. On the RTX 4090
it is as exact as libdevice's `sinf` and 6 per cent faster where the function's time counts (0.93 ps an evaluation
against 1.00, with 64 evaluations a value so that memory is not what is timed). `exp`, `log` and `tanh` of an f32
stay on libdevice there: by the same measure libdevice is 1.5 to 2.1 times faster than krn's kernels.

A `c64` on a CPU computes in f64 from its parts, with no call (one reduction for the sine and the cosine, one
exponential for the hyperbolic pair), and rounds once: 0.51 to 0.94 places where the rows on the f32 functions were
1.75 to 2.86, in a third to a half of the time. Every complex row also has a form for one value that computes only
the path that is the answer, where the row for a tile computes all of them and selects: the logarithm is half the
logarithm of the sum of the squares (no length function), the square root one root of that sum, the sine 2 products.
A `c128` logarithm on the M4 Pro CPU went from 7.14 to 2.81 ns a value, its sine from 4.50 to 1.68, and its square
root from 0.74 to 0.37. The tangent as one quotient is the row only where it measured the better over 16,384 values:
`c64` on both GPUs and `c128` on the Arm CPU.

A `c64` on the 2 GPUs takes the sine and the cosine of `exp`, `sin` and `tanh` from one f32 reduction (krn's kernel)
in place of 2 calls of the device. Over 16,384 values and with 8 evaluations a value, on the Apple M4 GPU: `exp` 2.89
places to 2.13 and 0.370 ns to 0.266, `sin` 3.70 to 3.16 and 0.587 to 0.400, `tanh` 4.48 to 3.94 and 0.700 to 0.528;
on the RTX 4090 the places are the same or better by 0.1 and the time is 13 to 26 per cent less. A `c128` on both
CPUs takes `exp`, `sin` and `tanh` from f64 kernels with no call (one reduction, one exponential): 1.3 to 1.7 times
faster, places within 0.4 of the rows on libm either way. The angle of a complex logarithm on a CPU is a branch-free
f64 kernel (one quotient into Cephes' `atan`): 0.34 ns a value against libm's 2.42 on the M4 Pro and 0.99 against
1.50 with glibc, 1.24 places in f64, so a `c64` logarithm is correctly rounded in both parts and a `c128` one went
from 2.80 to 1.12 ns on the M4 Pro.

What is not good yet. A fraction is its quotient rounded to f32 before the function, so a function that is steep
there loses places: `sin(22/7)` is 585 places off, `log` 31 and `exp` 7 (`via=T.f64` below gives 0.50). That is
the function of the f32 the fraction converts to, as an `i32` computes in f32: the default is the fast route and the
keyword the exact one. The complex functions on a GPU, and for `c128` anywhere, are a product or a quotient of 2 to
4 real functions of the same width, each 1 to 1.5 places off, so they are 1 to 4.2 places off, the tangent the
most, inside the gate of 5; `via=T.c128` is the exact route for a `c64`.

Where the vendor's function stays, measured against every route krn has. The sine of an f32 on the AVX2 host: a
kernel that is right at every size with no branch (the composed body past 1e15, selected) takes 0.70 ns a value and
the kernel behind a branch 0.70, where glibc takes 0.56. `exp`, `log` and `tanh` of an f32 on the RTX 4090:
libdevice is 1.5 to 2.1 times faster than krn's kernels. `log` of an f64 on both CPUs: fdlibm's form in lanes takes
the same time as libm. `exp` and `sin` of an f64 on the AVX2 host: glibc is faster than the kernel for `exp`, and
12 per cent slower for `sin` while within 0.51 places against 1.35.

An f64 on a CPU has 3 branch-free kernels, each on the CPUs it was measured the faster on. They trade places for
time where libm was correctly rounded, inside the gate of 5 places, and one body each turns them off. `tanh` on both
CPUs (a rational form below 0.625, the exponential above): 1.25 places at most; on the M4 Pro 0.83 ns a value to
0.53, where libm was within 0.54; on the AVX2 host 0.71 to 0.47, where glibc was within 2.05. `exp` on the Arm CPU:
0.71 to 0.33 ns, 0.96 places where libm was 0.50; the AVX2 host keeps glibc, which is faster than the kernel there.
`sin` on the Arm CPU up to a size of 1e6, libm past it: 0.83 to 0.50 ns and 0.89 places at most where libm was 0.80,
since the kernel carries what its reduction rounds away to the last rounding (without that it took 0.40 ns and was
1.35 places off); the AVX2 host keeps glibc, within 0.51. `log` keeps libm on both: fdlibm's form in lanes gains
nothing.

A `bf16` on the AVX2 host was 2 to 3 times slower than an `f16`: LLVM has no f32 to bfloat instruction there and
called a library function a value. The printer rounds by the bits now, the same code as ml_dtypes at 33.5 million
bit patterns, and `exp` went from 0.34 ns a value to 0.15.

**NVIDIA RTX 4090 (`sm_89`)**

| type | exp | log | sqrt | sin | tanh |
|---|---|---|---|---|---|
| `f16` | 0.006, 0.50 | 0.006, 0.50 | 0.006, 0.50 | 0.006, 0.50 | 0.006, 0.50 |
| `bf16` | 0.005, 0.50 | 0.006, 0.50 | 0.006, 0.50 | 0.006, 0.50 | 0.006, 0.50 |
| `f32` | 0.011, 1.62 | 0.011, 0.65 | 0.011, 0.50 | 0.010, 1.30 | 0.011, 1.69 |
| `f64` | 0.033, 0.76 | 0.059, 0.50 | 0.021, 0.50 | 0.037, 1.06 | 0.073, 1.05 |
| `i32` | 0.014, 0.44 | 0.015, 0.56 | 0.014, 0.37 | 0.014, 0.53 | 0.015, 0.49 |
| `i64` | 0.045, 0.43 | 0.068, 0.42 | 0.035, 0.49 | 0.054, 0.73 | 0.064, 0.41 |
| `q64` | 0.017, 6.68 | 0.015, 30.59 | 0.018, 0.79 | 0.018, 585.20 | 0.016, 1.79 |
| `c32` | 0.010, 0.50 | 0.011, 0.50 | 0.011, 0.50 | 0.011, 0.50 | 0.011, 0.50 |
| `c64` | 0.025, 2.42 | 0.025, 1.99 | 0.024, 1.00 | 0.021, 2.52 | 0.025, 3.63 |
| `c128` | 0.113, 2.31 | 0.319, 1.55 | 0.066, 1.03 | 0.183, 2.46 | 0.219, 3.31 |

**CPU of the card's host, 32 cores (`avx2`)**

| type | exp | log | sqrt | sin | tanh |
|---|---|---|---|---|---|
| `f16` | 0.124, 0.50 | 0.134, 0.50 | 0.123, 0.50 | 0.120, 0.50 | 0.128, 0.50 |
| `bf16` | 0.137, 0.50 | 0.181, 0.50 | 0.127, 0.50 | 0.363, 0.50 | 0.168, 0.50 |
| `f32` | 0.219, 0.50 | 0.229, 0.65 | 0.195, 0.50 | 0.330, 0.54 | 0.226, 1.12 |
| `f64` | 0.476, 0.50 | 0.463, 0.50 | 0.388, 0.50 | 0.652, 0.50 | 0.480, 0.89 |
| `i32` | 0.256, 0.44 | 0.351, 0.56 | 0.221, 0.37 | 0.379, 0.47 | 0.354, 0.49 |
| `i64` | 0.478, 0.43 | 0.479, 0.42 | 0.389, 0.49 | 0.672, 0.44 | 0.521, 0.41 |
| `q64` | 0.326, 5.68 | 0.332, 30.59 | 0.295, 0.79 | 0.456, 585.20 | 0.328, 1.26 |
| `c32` | 0.598, 0.50 | 0.746, 0.50 | 0.293, 0.50 | 0.707, 0.50 | 0.839, 0.50 |
| `c64` | 0.547, 0.52 | 0.728, 0.50 | 0.483, 0.50 | 0.679, 0.53 | 0.762, 0.51 |
| `c128` | 0.947, 1.82 | 1.003, 1.42 | 0.793, 1.03 | 0.977, 2.16 | 1.014, 3.17 |

**Apple M4 Pro GPU (`apple_m4`)**

| type | exp | log | sqrt | sin | tanh |
|---|---|---|---|---|---|
| `f16` | 0.163, 0.50 | 0.189, 0.50 | 0.185, 0.50 | 0.191, 0.50 | 0.194, 0.50 |
| `bf16` | 0.209, 0.50 | 0.209, 0.50 | 0.187, 0.50 | 0.239, 0.50 | 0.243, 0.50 |
| `f32` | 0.208, 0.91 | 0.211, 0.65 | 0.199, 0.50 | 0.243, 1.30 | 0.249, 1.12 |
| `i32` | 0.254, 0.56 | 0.256, 0.56 | 0.240, 0.37 | 0.260, 0.53 | 0.291, 0.49 |
| `i64` | refused | refused | refused | refused | refused |
| `q64` | 0.272, 5.68 | 0.271, 30.59 | 0.258, 0.79 | 0.326, 585.20 | 0.380, 1.26 |
| `c32` | 0.285, 0.50 | 0.491, 0.50 | 0.242, 0.50 | 0.359, 0.50 | 0.425, 0.50 |
| `c64` | 0.368, 1.98 | 0.664, 2.07 | 0.300, 1.00 | 0.481, 3.14 | 0.539, 3.63 |

**Apple M4 Pro CPU (`neon`)**

| type | exp | log | sqrt | sin | tanh |
|---|---|---|---|---|---|
| `f16` | 0.158, 0.50 | 0.176, 0.50 | 0.112, 0.50 | 0.161, 0.50 | 0.191, 0.50 |
| `bf16` | 0.157, 0.50 | 0.167, 0.50 | 0.113, 0.50 | 0.287, 0.50 | 0.186, 0.50 |
| `f32` | 0.169, 0.50 | 0.181, 0.65 | 0.117, 0.50 | 0.281, 0.51 | 0.188, 1.12 |
| `f64` | 0.337, 0.96 | 0.356, 0.50 | 0.227, 0.50 | 0.506, 0.72 | 0.517, 0.89 |
| `i32` | 0.275, 0.44 | 0.337, 0.56 | 0.160, 0.37 | 0.321, 0.47 | 0.410, 0.49 |
| `i64` | 0.406, 0.67 | 0.477, 0.42 | 0.259, 0.49 | 0.541, 0.44 | 0.584, 0.41 |
| `q64` | 0.280, 5.68 | 0.299, 30.59 | 0.224, 0.79 | 0.406, 585.20 | 0.308, 1.26 |
| `c32` | 0.580, 0.50 | 0.782, 0.50 | 0.382, 0.50 | 0.733, 0.50 | 0.784, 0.50 |
| `c64` | 0.586, 0.52 | 0.824, 0.50 | 0.390, 0.50 | 0.731, 0.53 | 0.799, 0.51 |
| `c128` | 0.947, 1.88 | 1.119, 1.21 | 0.352, 1.06 | 1.280, 2.35 | 1.198, 3.19 |

Scripts: `/tmp/krn/five/measure.py` (one JSON line a cell), `merge.py`, `doc2.py`.

## The exact route, by keyword

`via=` names the type a call computes in, and the result is rounded once to the type the call gives without it:
`sin(x, via=T.f64)` for a real operand, `sin(z, via=T.c128)` for a complex one. On the 3 devices with f64 it gives the
correctly rounded value (0.50) for all 5 functions; the Apple GPU has no f64 and refuses the keyword by name.
Measured over 2,048 operands, error in places of f32, and the cost against the default over 4.2 million values (33
million on the card):

| operand | default, largest error of the 5 | with `via` | cost of `via` |
|---|---|---|---|
| `f32` | 0.61 on the M4 Pro CPU, 1.69 on the avx2 host (`tanh`), 1.67 on the RTX 4090 (`tanh`) | 0.50 | 1.45 times on the CPUs, 6 times on the card |
| `q64` (a fraction) | 585 (`sin`), 31 (`log`), 7 (`exp`) on every device | 0.50 | 1.3 to 1.5 times on the CPUs, 5 times on the card |
| `c64` | 0.52 on the 2 CPUs (`exp`, `sin`), 3.63 on the 2 GPUs (`tanh`) | 0.50 | not timed |

Scripts: `/tmp/krn/five/f32_via.py`, `fraction_wide.py`, `complex_via.py`.

## Every cell: the route taken and what it was measured against

A route is kept where it was the fastest right one measured in turn on that device, inside the gate of `krn.math`
(1 per cent of the value) and inside any bound krn states for the function. "Vendor" is the device's own function.

**NVIDIA RTX 4090 (`sm_89`)**

| types | route | measured against | outcome |
|---|---|---|---|
| floats of 8 bits and fewer | a table of every code | the f32 function rounded once | no wrong code; one load a value |
| `f16`, `bf16` | NVIDIA's header functions, linked into the kernel | krn's own half definitions | the same code at every value, the same time |
| `f32` `exp`, `log`, `tanh` | vendor (libdevice) | krn's f32 kernels, 64 evaluations a value | libdevice 1.5 to 2.1 times faster |
| `f32` `sin` | krn's kernel up to 2**18, libdevice past it | libdevice | 6 per cent faster, the same 1.49 places |
| `f64`, all 4 | vendor (libdevice) | krn's f64 kernels, 8 evaluations a value | libdevice 1.2 to 1.5 times faster and as exact |
| `sqrt`, every float | the instruction | | correctly rounded |
| integers, fractions | the float of their width, f32 for a fraction | `via=T.f64` | the keyword is exact and 5 times the cost |
| `c64` | a row for one value; sine and cosine from one f32 reduction | the rows on 2 device calls | 13 to 26 per cent less time, places the same or better |
| `c128` | a row for one value | the rows that compute every path | 1.1 to 1.6 times faster; the quotient tangent lost and is not used |

**CPU of the card's host (`avx2`)**

| types | route | measured against | outcome |
|---|---|---|---|
| floats of 8 bits and fewer | a table of every code | the f32 function rounded once | no wrong code |
| `f16` | krn's f32 lane kernels, rounded once | glibc's f32 functions | 1.7 to 2.1 times faster |
| `bf16` | the same, with f32 to `bf16` by its bits | LLVM's library call a value | the conversion 0.30 ns a value to 0.15, `exp` 0.34 to 0.15 |
| `f32` `exp`, `log`, `tanh` | krn's lane kernels (`exp` in f64 lanes) | glibc | up to 3 times faster (`tanh`), inside the stated bounds |
| `f32` and `bf16` `sin` | vendor (glibc) | the kernel behind a branch; a kernel with no branch at all | 0.70 and 0.70 ns a value against glibc's 0.56 |
| `f64` `tanh` | krn's kernel | glibc | 0.71 ns to 0.47, 2.05 places to 1.25 |
| `f64` `exp`, `sin`, `log` | vendor (glibc) | krn's f64 kernels | slower, 12 per cent faster but 1.35 places against 0.51, and the same time |
| integers | the float of their width, the conversion checked for exactness | the conversion written out, unchecked | the check costs 16 per cent; `x.to(T.f32)` skips it |
| `c64`, `c32` | f64 kernels on the parts, rounded once | the rows on glibc's f32 functions | 1.1 to 3.4 times faster, 0.50 to 0.53 places |
| `c128` | f64 kernels with no call; the angle of `log` from a kernel | the rows on glibc | 1.3 to 2.7 times faster, places within 0.4 |

**Apple M4 Pro GPU (`apple_m4`)**

| types | route | measured against | outcome |
|---|---|---|---|
| floats of 8 bits and fewer | a table of every code | the f32 function rounded once | no wrong code |
| `f16` | vendor (Metal's f16 functions) | the f32 kernels rounded once, which `bf16` takes | Metal's are 0 to 0.05 ns a value faster |
| `f32` `exp`, `log`, `tanh` | krn's f32 kernels | Metal | faster for `log` and `tanh`, 0.9, 0.65 and 1.1 places against 1.4, 2.1 and 2.1 |
| `f32` `sin` | krn's kernel below 2**13, the composed body past it | Metal | 0.110 ns a value against 0.155, 1.49 places against 2.78 |
| integers and fractions of 64 bits | refused by name | | the device has no f64 |
| `c64` | a row for one value; sine and cosine from one f32 reduction | the rows on Metal's functions | 1.3 to 3 times faster, 0.5 to 0.8 places better |

**Apple M4 Pro CPU (`neon`)**

| types | route | measured against | outcome |
|---|---|---|---|
| floats of 8 bits and fewer | a table of every code | the f32 function rounded once | no wrong code |
| `f16`, `bf16` | krn's f32 lane kernels, rounded once | libm's f32 functions | 1.2 to 5 times faster |
| `f32`, all 4 | krn's lane kernels (`exp` and `sin` reduce in f64) | libm | 1.1 to 2.3 times faster, inside the stated bounds |
| `f64` `exp`, `sin`, `tanh` | krn's f64 kernels | libm | 2.1, 1.6 and 1.6 times faster; 0.96, 0.89 and 1.25 places against 0.50, 0.80 and 0.54 |
| `f64` `log` | vendor (libm) | fdlibm's form in lanes | the same time |
| integers | the float of their width, the conversion checked for exactness | the conversion written out, unchecked | the check costs 0.09 ns a value; `x.to(T.f32)` skips it |
| `c64`, `c32` | f64 kernels on the parts, rounded once | the rows on libm's f32 functions | 1.7 to 3.6 times faster, 0.50 to 0.53 places |
| `c128` | f64 kernels with no call; the angle of `log` from a kernel | the rows on libm | 1.5 to 6 times faster, places within 0.4 |

2 things would move cells that stay as they are, and both are the same change to the compiler, not to a function:
a loop that runs its common path in SIMD lanes and takes the rare values in a second pass. It is what the sine of
an f32 needs on AVX2 (sizes past 1e15) and what the checked conversion of an integer needs on both CPUs (the
values a float does not hold).

## The sine on every type

Asked by the owner on 2026-11-20: "I wanna know for the sin function the times for each dtype and device in a table.
Then another table with the precision / error in a comparable scale." `sin` of `krn.math` with no keyword, on the 35 number types a
tensor holds. 11 more names of `krn.types` have no row: `u3`, `u5`, `u6`, `u7` and `i3` have no storage type (a
value of one exists only inside a kernel), and a packed word (`i8x4`, `u8x4`, `i16x2`, `u16x2`, `f16x2`, `bf16x2`) has
no sine: the call is refused by name. The RTX 5080 (`sm_120a`) is the one device here that computes an f128. Scripts: `/tmp/krn/five/sin_table.py`, `f128_sin_cell.py`, `sin_tables2.py`.

Time, nanoseconds a value: the median of 9 launches over 67 million values on the 2 card hosts and 4.2 million on
the Mac (half as many for a type of 8 bytes or more, 4.2 million for an f128). On the 2 cards a type of 4 bytes or
fewer is bound by memory.

| type | RTX 5080 | RTX 4090 | AVX2 CPU, 32 cores | Apple M4 Pro GPU | Apple M4 Pro CPU |
|---|---|---|---|---|---|
| `f4e2m1` | 0.006 | 0.004 | 0.060 | 0.142 | 0.129 |
| `f6e2m3` | 0.006 | 0.004 | 0.059 | 0.145 | 0.122 |
| `f6e3m2` | 0.005 | 0.004 | 0.064 | 0.146 | 0.128 |
| `f8e4m3fn` | 0.005 | 0.004 | 0.065 | 0.206 | 0.123 |
| `f8e5m2` | 0.005 | 0.005 | 0.060 | 0.144 | 0.121 |
| `f8e4m3fnuz` | 0.005 | 0.004 | 0.062 | 0.207 | 0.125 |
| `f8e5m2fnuz` | 0.005 | 0.004 | 0.067 | 0.216 | 0.120 |
| `e8m0` | 0.005 | 0.004 | 0.063 | 0.142 | 0.125 |
| `f16` | 0.006 | 0.007 | 0.130 | 0.199 | 0.149 |
| `bf16` | 0.006 | 0.006 | 0.355 | 0.242 | 0.288 |
| `f32` | 0.011 | 0.012 | 0.317 | 0.234 | 0.281 |
| `f64` | 0.050 | 0.041 | 0.651 | refused | 0.502 |
| `f128` | 1.425 | refused | refused | refused | refused |
| `u1` | 0.007 | 0.006 | 0.105 | 0.159 | 0.173 |
| `i2` | 0.007 | 0.006 | 0.133 | 0.206 | 0.176 |
| `u2` | 0.008 | 0.006 | 0.139 | 0.200 | 0.173 |
| `i4` | 0.007 | 0.006 | 0.136 | 0.201 | 0.183 |
| `u4` | 0.008 | 0.005 | 0.132 | 0.201 | 0.169 |
| `i8` | 0.005 | 0.005 | 0.104 | 0.234 | 0.151 |
| `u8` | 0.006 | 0.005 | 0.099 | 0.164 | 0.151 |
| `i16` | 0.012 | 0.011 | 0.435 | 0.235 | 0.303 |
| `u16` | 0.011 | 0.011 | 0.512 | 0.313 | 0.295 |
| `i32` | 0.016 | 0.015 | 0.359 | 0.263 | 0.321 |
| `u32` | 0.017 | 0.014 | 0.363 | 0.259 | 0.300 |
| `i64` | 0.072 | 0.054 | 0.679 | refused | 0.542 |
| `u64` | 0.063 | 0.052 | 0.731 | refused | 0.520 |
| `q16` | 0.009 | 0.009 | 0.346 | 0.280 | 0.373 |
| `q32` | 0.011 | 0.012 | 0.350 | 0.270 | 0.358 |
| `q64` | 0.016 | 0.015 | 0.389 | 0.325 | 0.400 |
| `q128` | 0.074 | 0.058 | 0.768 | refused | 0.600 |
| `c8` | 0.006 | 0.005 | 0.064 | 0.144 | 0.128 |
| `c16` | 0.009 | 0.007 | 0.121 | 0.210 | 0.138 |
| `c32` | 0.011 | 0.011 | 0.704 | 0.365 | 0.738 |
| `c64` | 0.025 | 0.024 | 0.687 | 0.477 | 0.724 |
| `c128` | 0.251 | 0.191 | 0.981 | refused | 1.103 |

Error, per cent of the exact value: the largest over every code of a float of 8 bits or fewer and over 2,048 drawn
operands of any other type, against mpmath's sine of the value the operand holds. The last column is the same
measure for the exact value rounded once to the result type, the least any route could give on those operands.

| type | RTX 5080 | RTX 4090 | AVX2 CPU, 32 cores | Apple M4 Pro GPU | Apple M4 Pro CPU | least the type allows |
|---|---|---|---|---|---|---|
| `f4e2m1` | 100 | 100 | 100 | 100 | 100 | 100 |
| `f6e2m3` | 16.2 | 16.2 | 16.2 | 16.2 | 16.2 | 16.2 |
| `f6e3m2` | 11.4 | 11.4 | 11.4 | 11.4 | 11.4 | 11.4 |
| `f8e4m3fn` | 10.3 | 10.3 | 10.3 | 10.3 | 10.3 | 10.3 |
| `f8e5m2` | 10.7 | 10.7 | 10.7 | 10.7 | 10.7 | 10.7 |
| `f8e4m3fnuz` | 5.47 | 5.47 | 5.47 | 5.47 | 5.47 | 5.47 |
| `f8e5m2fnuz` | 10.7 | 10.7 | 10.7 | 10.7 | 10.7 | 10.7 |
| `e8m0` | 18.8 | 18.8 | 18.8 | 18.8 | 18.8 | not computed |
| `f16` | 0.045 | 0.045 | 0.045 | 0.045 | 0.045 | 0.045 |
| `bf16` | 0.373 | 0.373 | 0.373 | 0.373 | 0.373 | 0.373 |
| `f32` | 1.1e-05 | 1e-05 | 5.7e-06 | 1e-05 | 5.7e-06 | 5.7e-06 |
| `f64` | 1.7e-14 | 1.7e-14 | 1.1e-14 | refused | 1.1e-14 | 1.1e-14 |
| `f128` | 9.3e-33 | refused | refused | refused | refused | 9.3e-33 |
| `u1` | 0.019 | 0.019 | 0.019 | 0.019 | 0.019 | 0.019 |
| `i2` | 0.019 | 0.019 | 0.019 | 0.019 | 0.019 | 0.019 |
| `u2` | 0.019 | 0.019 | 0.019 | 0.019 | 0.019 | 0.019 |
| `i4` | 0.043 | 0.043 | 0.043 | 0.043 | 0.043 | 0.043 |
| `u4` | 0.043 | 0.043 | 0.043 | 0.043 | 0.043 | 0.043 |
| `i8` | 0.043 | 0.043 | 0.043 | 0.043 | 0.043 | 0.043 |
| `u8` | 0.043 | 0.043 | 0.043 | 0.043 | 0.043 | 0.043 |
| `i16` | 0.043 | 0.043 | 0.043 | 0.043 | 0.043 | 0.043 |
| `u16` | 0.043 | 0.043 | 0.043 | 0.043 | 0.043 | 0.043 |
| `i32` | 4.5e-06 | 4.5e-06 | 4.5e-06 | 4.5e-06 | 4.5e-06 | 4.5e-06 |
| `u32` | 4.5e-06 | 4.5e-06 | 4.5e-06 | 4.5e-06 | 4.5e-06 | 4.5e-06 |
| `i64` | 1.2e-14 | 1.2e-14 | 6.5e-15 | refused | 6.5e-15 | 6.5e-15 |
| `u64` | 1.2e-14 | 1.2e-14 | 6.5e-15 | refused | 6.5e-15 | 6.5e-15 |
| `q16` | 0.0054 | 0.0054 | 0.0054 | 0.0054 | 0.0054 | 5.7e-06 |
| `q32` | 0.0054 | 0.0054 | 0.0054 | 0.0054 | 0.0054 | 5.7e-06 |
| `q64` | 0.0054 | 0.0054 | 0.0054 | 0.0054 | 0.0054 | 5.7e-06 |
| `q128` | 5e-12 | 5e-12 | 5e-12 | refused | 5e-12 | 1.1e-14 |
| `c8` | 100 | 100 | 100 | 100 | 100 | 100 |
| `c16` | 5.82 | 5.82 | 5.82 | 5.82 | 5.82 | 5.82 |
| `c32` | 0.047 | 0.047 | 0.047 | 0.047 | 0.047 | 0.047 |
| `c64` | 2.1e-05 | 1.7e-05 | 5.6e-06 | 2.1e-05 | 5.6e-06 | 5.6e-06 |
| `c128` | 2.9e-14 | 2.9e-14 | 2.6e-14 | refused | 2.7e-14 | 1.1e-14 |

What the 2 tables show. A float of 8 bits or fewer, an `f16`, a `bf16`, every integer, a `c32` and an f128 are at
the least their type allows on every device that has them. An f32 and a `c64` are at it on the 2 CPUs and within 2
to 4 times of it on the GPUs. A fraction is 1,000 times off its least (its quotient is rounded to f32 first;
`via=T.f64` is the exact route). An `i16` and a `u16` are slow on the CPUs (0.30 to 0.51 ns a value): their
conversion to f16 is checked. An f128 sine takes 1.42 ns a value on the RTX 5080, 35 times an f64 there: it is
NVIDIA's `__nv_fp128_sin`, a call a value.

## Every type on the RTX 5080 (2026-11-20)

This supersedes the sine tables above for the RTX 5080. Each cell is the function called with no keyword on
operands of the type, with results stored in the same type. Operands are those whose exact result the type holds:
every value of a type of 16 bits or fewer, and 4,096 drawn ones of a wider type (floats half in [-10, 10] and half
of sizes 1e-6 to 1e3, integers half within 100 of zero and half of any size, fraction parts to 2,000, complex parts
in [-4, 4]). The records and the scripts that made them (`all_types.py` for errors, `time_types.py` for times,
`final_table.py`) are kept in `tmp/bench/every-type-rtx5080/` until the lake drive returns.

Time is in picoseconds a value: the median of 15 launches over device tensors of 134 million values (33 million for
a type of 8 bytes or more, 16.7 million for the packed `u2`, `u4`, `i2` and `i4`, whose host copy packs element by
element), the launch's fixed part included. `copy` is a kernel that only copies the type, the floor of memory
traffic. `launch µs` is the fixed time of a launch, from the same cells at an eighth of the size: about 0.6 ms
where the kernel can raise (integers and fractions), which is most of the time of the 4 packed rows.

Error is the largest distance to mpmath's value at 50 digits in units of the last place of the type at that value;
0.5 is the correctly rounded result. The unit is the gap of the type's grid for a float, 1 for an integer, the
power-of-two denominator a fraction of that size takes, and for a complex result the larger part's distance in the
units of the larger exact part. A complex operand on a branch cut is left out, since mpmath holds no signed zero.

| type | copy | exp | log | sqrt | sin | tanh | launch µs | exp ulp | log ulp | sqrt ulp | sin ulp | tanh ulp |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| u1 | 5.0 | 6.3 | 6.3 | 7.5 | 6.4 | 4.4 | 627 | 0.00 | 0.00 | 0.00 | 0.16 | 0.24 |
| u2 | 4.4 | 37.7 | 38.6 | 42.0 | 38.5 | 4.7 | 630 | 0.28 | 0.31 | 0.41 | 0.16 | 0.24 |
| u3 | 4.7 | 6.5 | 6.2 | 7.4 | 7.5 | 4.8 | 617 | 0.39 | 0.39 | 0.45 | 0.34 | 0.24 |
| u4 | 4.5 | 50.2 | 41.1 | 40.2 | 40.8 | 5.2 | 646 | 0.39 | 0.48 | 0.46 | 0.42 | 0.24 |
| u5 | 4.9 | 6.8 | 6.6 | 7.4 | 6.8 | 4.5 | 682 | 0.39 | 0.48 | 0.48 | 0.42 | 0.24 |
| u6 | 4.8 | 6.4 | 7.2 | 7.8 | 7.0 | 4.8 | 670 | 0.40 | 0.50 | 0.48 | 0.47 | 0.24 |
| u7 | 4.8 | 6.4 | 7.1 | 7.4 | 6.7 | 4.9 | 604 | 0.40 | 0.50 | 0.49 | 0.50 | 0.24 |
| u8 | 4.8 | 6.6 | 6.5 | 7.2 | 6.9 | 4.4 | 583 | 0.41 | 0.50 | 0.49 | 0.50 | 0.24 |
| u16 | 5.8 | 7.9 | 7.5 | 7.9 | 7.4 | 6.0 | 709 | 0.47 | 0.50 | 0.50 | 0.50 | 0.24 |
| u32 | 10.8 | 12.2 | 12.2 | 12.2 | 12.2 | 10.7 | 553 | 0.48 | 0.50 | 0.50 | 0.50 | 0.24 |
| u64 | 21.2 | 28.1 | 28.8 | 29.0 | 28.6 | 22.4 | 640 | 0.48 | 0.50 | 0.50 | 0.50 | 0.24 |
| i1 | 4.4 | 6.8 | – | 6.4 | 6.2 | 4.5 | 677 | 0.37 | – | 0.00 | 0.16 | 0.24 |
| i2 | 4.9 | 39.7 | 40.9 | 39.7 | 43.7 | 5.4 | 710 | 0.37 | 0.00 | 0.00 | 0.16 | 0.24 |
| i3 | 5.1 | 6.7 | 6.6 | 7.8 | 6.6 | 4.5 | 649 | 0.37 | 0.31 | 0.41 | 0.24 | 0.24 |
| i4 | 5.0 | 43.1 | 43.7 | 48.0 | 47.8 | 5.4 | 698 | 0.39 | 0.39 | 0.45 | 0.34 | 0.24 |
| i5 | 4.4 | 6.8 | 6.7 | 7.9 | 7.0 | 4.9 | 747 | 0.39 | 0.48 | 0.46 | 0.46 | 0.24 |
| i6 | 4.5 | 7.1 | 7.1 | 7.8 | 6.6 | 4.5 | 613 | 0.39 | 0.48 | 0.48 | 0.46 | 0.24 |
| i7 | 5.1 | 6.3 | 6.4 | 7.5 | 6.7 | 4.3 | 596 | 0.40 | 0.50 | 0.48 | 0.48 | 0.24 |
| i8 | 4.7 | 6.4 | 6.3 | 7.4 | 6.7 | 4.9 | 599 | 0.40 | 0.50 | 0.49 | 0.50 | 0.24 |
| i16 | 5.5 | 7.5 | 7.3 | 7.7 | 7.3 | 5.5 | 574 | 0.47 | 0.50 | 0.50 | 0.50 | 0.24 |
| i32 | 10.2 | 12.2 | 12.1 | 12.3 | 12.3 | 10.4 | 626 | 0.48 | 0.50 | 0.50 | 0.50 | 0.24 |
| i64 | 21.3 | 29.2 | 29.2 | 29.2 | 29.3 | 21.3 | 705 | 0.48 | 0.50 | 0.50 | 0.50 | 0.24 |
| f3e1m1 | 5.1 | 5.3 | 5.3 | 5.3 | 5.3 | 5.3 | 13 | 0.37 | 0.31 | 0.41 | 0.16 | 0.24 |
| f4e1m2 | 4.5 | 5.3 | 5.5 | 5.5 | 5.5 | 5.3 | 10 | 0.56 | 0.51 | 0.54 | 0.32 | 0.48 |
| f4e2m1 | 4.4 | 4.8 | 5.0 | 4.5 | 4.4 | 4.9 | 3 | 0.45 | 0.42 | 0.46 | 0.49 | 0.48 |
| f5e1m3 | 4.8 | 5.7 | 5.6 | 5.4 | 5.7 | 5.7 | 6 | 0.59 | 0.71 | 0.71 | 0.47 | 0.61 |
| f5e2m2 | 4.8 | 5.7 | 5.7 | 5.7 | 5.8 | 5.3 | 1 | 0.59 | 0.45 | 0.71 | 0.44 | 0.61 |
| f5e3m1 | 4.9 | 5.3 | 5.7 | 5.3 | 5.3 | 5.7 | 9 | 0.57 | 0.48 | 0.54 | 0.38 | 0.54 |
| f6e2m3 | 4.4 | 4.9 | 4.5 | 4.8 | 4.6 | 4.5 | 2 | 0.50 | 0.49 | 0.49 | 0.50 | 0.47 |
| f6e3m2 | 4.3 | 4.8 | 4.5 | 5.0 | 5.2 | 4.5 | -0 | 0.50 | 0.49 | 0.48 | 0.47 | 0.47 |
| f6e4m1 | 4.7 | 5.7 | 5.6 | 5.3 | 5.7 | 5.7 | 8 | 0.59 | 0.53 | 0.54 | 0.38 | 0.54 |
| f7e2m4 | 4.7 | 6.4 | 6.5 | 6.5 | 6.5 | 6.5 | 31 | 0.74 | 0.66 | 0.73 | 0.73 | 0.74 |
| f7e3m3 | 4.7 | 5.2 | 5.3 | 5.7 | 5.3 | 5.3 | 14 | 0.49 | 0.64 | 0.49 | 0.54 | 0.48 |
| f7e4m2 | 4.4 | 5.2 | 5.3 | 5.3 | 5.6 | 5.3 | 12 | 0.75 | 0.74 | 0.71 | 0.74 | 0.61 |
| f7e5m1 | 4.4 | 5.7 | 5.9 | 6.1 | 6.1 | 5.7 | 5 | 0.49 | 0.48 | 0.46 | 0.50 | 0.46 |
| f8e3m4 | 4.5 | 4.8 | 4.5 | 4.5 | 4.4 | 4.5 | 6 | 0.50 | 0.50 | 0.50 | 0.49 | 0.50 |
| f8e4m3fn | 4.3 | 4.8 | 4.5 | 4.8 | 4.4 | 4.5 | 3 | 0.50 | 0.48 | 0.49 | 0.49 | 0.48 |
| f8e4m3fnuz | 4.4 | 4.8 | 5.0 | 4.5 | 4.8 | 4.5 | -0 | 0.50 | 0.48 | 0.49 | 0.49 | 0.48 |
| f8e5m2 | 4.4 | 4.8 | 5.0 | 4.5 | 4.5 | 5.0 | 4 | 0.50 | 0.49 | 0.48 | 0.49 | 0.47 |
| f8e5m2fnuz | 4.4 | 4.4 | 4.5 | 4.4 | 4.4 | 4.5 | 7 | 0.50 | 0.49 | 0.48 | 0.49 | 0.47 |
| e8m0 | 4.4 | 4.4 | 4.8 | 4.5 | 4.4 | 4.5 | 6 | 0.46 | 0.49 | 0.41 | 0.49 | 0.48 |
| f16 | 6.1 | 5.6 | 5.5 | 5.5 | 5.9 | 5.6 | 16 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 |
| bf16 | 5.9 | 5.8 | 5.5 | 5.8 | 7.3 | 5.6 | 15 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 |
| f32 | 11.2 | 10.8 | 10.8 | 10.2 | 11.0 | 10.2 | 27 | 1.62 | 0.77 | 0.50 | 1.26 | 1.66 |
| f64 | 23.2 | 40.9 | 74.5 | 20.8 | 51.4 | 89.9 | 34 | 0.78 | 0.50 | 0.50 | 1.23 | 1.10 |
| f128 | 44.4 | 1228 | 1356 | 42.8 | 1359 | 1929 | 119 | 0.54 | 0.52 | 0.50 | 0.54 | 0.50 |
| c8 | 4.3 | 4.4 | 5.0 | 4.9 | 4.4 | 4.5 | 4 | 0.50 | 0.50 | 0.50 | 0.49 | 0.49 |
| c16 | 5.5 | 7.2 | 15.1 | 14.4 | 11.4 | 12.8 | 54 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 |
| c32 | 10.8 | 11.0 | 10.2 | 10.8 | 10.7 | 10.6 | 34 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 |
| c64 | 21.4 | 21.3 | 21.3 | 21.1 | 23.1 | 21.3 | -25 | 2.74 | 1.76 | 1.11 | 3.60 | 4.40 |
| c128 | 41.1 | 142 | 417 | 92.8 | 252 | 311 | 79 | 1.90 | 2.02 | 1.09 | 2.35 | 4.27 |
| q16 | 6.0 | 10.8 | 11.2 | 11.1 | 11.7 | 11.1 | 629 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 |
| q32 | 11.0 | 12.2 | 12.3 | 12.2 | 12.8 | 12.2 | 606 | 0.50 | 0.50 | 0.50 | 0.52 | 0.50 |
| q64 | 22.6 | 250 | 285 | 233 | 258 | 301 | 303 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 |
| q128 | 41.3 | 248 | 281 | 234 | 258 | 303 | 327 | 1.8e+04 | 1.45e+03 | 810 | 2.91e+05 | 1.31e+03 |

The floats below 8 bits with no table of their own compute in the 8-bit float that holds them (owner, 2026-11-20).
The same cells with `via=T.f32`, which rounds once:

| type | route | exp ps | log ps | sqrt ps | sin ps | tanh ps | exp ulp | log ulp | sqrt ulp | sin ulp | tanh ulp |
|---|---|---|---|---|---|---|---|---|---|---|---|
| f3e1m1 | default | 5.3 | 5.3 | 5.3 | 5.3 | 5.3 | 0.37 | 0.31 | 0.41 | 0.16 | 0.24 |
| f3e1m1 | via=T.f32 | 5.8 | 6.1 | 6.2 | 5.7 | 5.5 | 0.37 | 0.31 | 0.41 | 0.16 | 0.24 |
| f4e1m2 | default | 5.3 | 5.5 | 5.5 | 5.5 | 5.3 | 0.56 | 0.51 | 0.54 | 0.32 | 0.48 |
| f4e1m2 | via=T.f32 | 5.3 | 5.6 | 6.2 | 5.6 | 5.3 | 0.45 | 0.49 | 0.46 | 0.32 | 0.48 |
| f4e2m1 | default | 4.8 | 5.0 | 4.5 | 4.4 | 4.9 | 0.45 | 0.42 | 0.46 | 0.49 | 0.48 |
| f4e2m1 | via=T.f32 | 5.1 | 5.2 | 5.0 | 5.2 | 5.1 | 0.45 | 0.42 | 0.46 | 0.49 | 0.48 |
| f5e1m3 | default | 5.7 | 5.6 | 5.4 | 5.7 | 5.7 | 0.59 | 0.71 | 0.71 | 0.47 | 0.61 |
| f5e1m3 | via=T.f32 | 5.8 | 6.2 | 6.2 | 5.7 | 5.9 | 0.47 | 0.45 | 0.48 | 0.47 | 0.46 |
| f5e2m2 | default | 5.7 | 5.7 | 5.7 | 5.8 | 5.3 | 0.59 | 0.45 | 0.71 | 0.44 | 0.61 |
| f5e2m2 | via=T.f32 | 5.5 | 5.6 | 6.0 | 6.1 | 5.4 | 0.48 | 0.45 | 0.48 | 0.44 | 0.46 |
| f5e3m1 | default | 5.3 | 5.7 | 5.3 | 5.3 | 5.7 | 0.57 | 0.48 | 0.54 | 0.38 | 0.54 |
| f5e3m1 | via=T.f32 | 5.3 | 5.6 | 6.2 | 6.0 | 5.9 | 0.49 | 0.48 | 0.46 | 0.38 | 0.46 |
| f6e2m3 | default | 4.9 | 4.5 | 4.8 | 4.6 | 4.5 | 0.50 | 0.49 | 0.49 | 0.50 | 0.47 |
| f6e2m3 | via=T.f32 | 5.0 | 4.8 | 5.2 | 4.8 | 4.7 | 0.50 | 0.49 | 0.49 | 0.50 | 0.47 |
| f6e3m2 | default | 4.8 | 4.5 | 5.0 | 5.2 | 4.5 | 0.50 | 0.49 | 0.48 | 0.47 | 0.47 |
| f6e3m2 | via=T.f32 | 4.6 | 5.2 | 5.0 | 5.1 | 5.0 | 0.50 | 0.49 | 0.48 | 0.47 | 0.47 |
| f6e4m1 | default | 5.7 | 5.6 | 5.3 | 5.7 | 5.7 | 0.59 | 0.53 | 0.54 | 0.38 | 0.54 |
| f6e4m1 | via=T.f32 | 5.2 | 6.1 | 6.3 | 6.1 | 5.9 | 0.49 | 0.48 | 0.46 | 0.38 | 0.46 |
| f7e2m4 | default | 6.4 | 6.5 | 6.5 | 6.5 | 6.5 | 0.74 | 0.66 | 0.73 | 0.73 | 0.74 |
| f7e2m4 | via=T.f32 | 5.2 | 5.5 | 6.1 | 6.1 | 5.5 | 0.50 | 0.49 | 0.50 | 0.49 | 0.48 |
| f7e3m3 | default | 5.2 | 5.3 | 5.7 | 5.3 | 5.3 | 0.49 | 0.64 | 0.49 | 0.54 | 0.48 |
| f7e3m3 | via=T.f32 | 5.3 | 5.6 | 5.5 | 5.7 | 5.4 | 0.49 | 0.47 | 0.49 | 0.49 | 0.48 |
| f7e4m2 | default | 5.2 | 5.3 | 5.3 | 5.6 | 5.3 | 0.75 | 0.74 | 0.71 | 0.74 | 0.61 |
| f7e4m2 | via=T.f32 | 5.3 | 5.7 | 6.5 | 6.1 | 5.4 | 0.50 | 0.49 | 0.48 | 0.49 | 0.47 |
| f7e5m1 | default | 5.7 | 5.9 | 6.1 | 6.1 | 5.7 | 0.49 | 0.48 | 0.46 | 0.50 | 0.46 |
| f7e5m1 | via=T.f32 | 5.3 | 6.0 | 5.9 | 6.1 | 5.9 | 0.49 | 0.48 | 0.46 | 0.50 | 0.46 |

On this card the 2 routes cost the same within the noise of the measurement (about 0.5 ps), and f32 is exact to
0.5 where the 8-bit float reaches 0.75, since its result is rounded twice.
