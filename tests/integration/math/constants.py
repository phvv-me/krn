"""Names the modules of the math table share."""

import re
from typing import cast

import ml_dtypes
import numpy as np
from kbench.protocol import Protocol

from ...helpers import byte_types

RESULT = "cell_result"  # the local each result is bound to, which no body of `krn.math` names
ELEMENTS = 1 << 20  # the elements of the launch that times a cell (`readers`)
VERSION = re.compile(r"_(native|precise|approx)$")  # the end of the name of a cell that names a version
# the 30 basic functions of one value, in the order the site's table shows them: the 5 measured in every version
# and every number type first, then the trigonometric, the exponential, the power and the rounding ones
BASIC = (
    "exp", "log", "sqrt", "sin", "tanh",
    "cos", "tan", "asin", "acos", "atan", "atan2", "sinh", "cosh",
    "exp2", "expm1", "log2", "log10", "log1p", "pow", "rsqrt", "hypot",
    "sigmoid", "erf", "abs", "floor", "ceil", "round", "trunc", "fmin", "fmax",
)  # fmt: skip
# how that launch is timed: it takes under a millisecond, so a series is long, and the difference of 2 medians
# needs each known to half a per cent (`SETTLED`), which 2000 isolated calls reach (the old adaptive cap)
STEADY = Protocol(singles=2000, run_seconds=30.0)
SETTLED = 0.005  # the half width of a median's 95 per cent interval, relative to it, that counts as known
# the number types of the table, each with the NumPy type that holds its values on the host
# ml_dtypes declares bfloat16 as a plain `np.generic`, though it is a float type that NumPy arrays hold: the cast
# says what its stubs leave out, so the grid helpers take it as they take float16
BFLOAT16 = cast("type[np.floating]", ml_dtypes.bfloat16)
FLOATS: dict[str, type[np.floating]] = {"f16": np.float16, "bf16": BFLOAT16, "f32": np.float32, "f64": np.float64}
INTEGERS: dict[str, type[np.integer]] = {
    "i8": np.int8, "i16": np.int16, "i32": np.int32, "i64": np.int64, "u8": np.uint8, "u16": np.uint16,
    "u32": np.uint32, "u64": np.uint64,
}  # fmt: skip
# NumPy has no complex type of two float16 parts: a c32 array is a record of the two, the real part first
HALF_COMPLEX = np.dtype([("real", np.float16), ("imag", np.float16)])
# a fraction is a record of its two integers, the numerator first: q64 is an int32 and a uint32
RATIONALS: dict[str, np.dtype] = {
    f"q{2 * bits}": np.dtype([("num", f"int{bits}"), ("den", f"uint{bits}")]) for bits in (8, 16, 32, 64)
}
# a float of 8 bits or fewer is one code a byte on the host, as ml_dtypes holds it; a cell compares codes
NARROW: dict[str, type[np.generic]] = {
    "f8e4m3fn": ml_dtypes.float8_e4m3fn, "f8e5m2": ml_dtypes.float8_e5m2, "f6e2m3": ml_dtypes.float6_e2m3fn,
    "f6e3m2": ml_dtypes.float6_e3m2fn, "f4e2m1": ml_dtypes.float4_e2m1fn, "f8e4m3fnuz": ml_dtypes.float8_e4m3fnuz,
    "f8e5m2fnuz": ml_dtypes.float8_e5m2fnuz,
}  # fmt: skip
NUMPY: dict[str, type[np.generic] | np.dtype] = {
    **FLOATS, **INTEGERS, "u1": np.bool_, "c32": HALF_COMPLEX, "c64": np.complex64, "c128": np.complex128,
    **RATIONALS, **NARROW,
}  # fmt: skip
# a number type below a byte, which no host library names: a record of the one byte that holds each element
BYTES: dict[str, np.dtype] = {
    label: np.dtype([(label, np.int8 if signed else np.uint8)]) for label, (_, signed) in byte_types.WHOLE.items()
} | {label: np.dtype([(label, np.uint8)]) for label in byte_types.FLOATS}
# the float type of each part of a complex host type
PARTS: dict[np.dtype, type[np.floating]] = {
    HALF_COMPLEX: np.float16, np.dtype(np.complex64): np.float32, np.dtype(np.complex128): np.float64,
}  # fmt: skip
