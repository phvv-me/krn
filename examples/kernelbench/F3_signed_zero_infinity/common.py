"""Correctness folder F3: the sign, copysign, zero and NaN tests of each float16 pattern, from its bits, no library.

The sign is bit 15. For a number, copysign(1, x) is +1 or -1 by that bit, and a pattern is zero when its magnitude
bits are all zero, so +0 and -0 both are. The sign of a NaN is unspecified (numerics.md: NaN payload and sign are
unspecified, signed zero is exact), so a NaN row has NaN in the sign columns and only its NaN test is checked. The
reference has one row per pattern and four columns: copysign(1, x), the sign bit, the zero test and the NaN test, as
float64.
"""

import numpy as np


def is_nan(code: int) -> bool:
    """A pattern is NaN when its exponent is all ones and its mantissa is not zero."""
    return (code & 0x7C00) == 0x7C00 and (code & 0x03FF) != 0


def reference(codes: np.ndarray) -> np.ndarray:
    """The four columns for each pattern: shape (codes, 4), float64."""
    rows = []
    for code in codes:
        code = int(code)
        if is_nan(code):
            rows.append((float("nan"), float("nan"), 0.0, 1.0))
            continue
        sign_bit = code >> 15
        rows.append((-1.0 if sign_bit else 1.0, float(sign_bit), float((code & 0x7FFF) == 0), 0.0))
    return np.array(rows, np.float64)
