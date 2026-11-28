"""Correctness folder F9 (fp6 codes): every code of the two 6-bit float formats, decoded and re-encoded in closed form.

The OCP Microscaling Formats (MX) Specification v1.0 defines the FP6 element formats E2M3 (two exponent bits, bias 1,
three mantissa bits) and E3M2 (three exponent bits, bias 3, two mantissa bits). Neither has infinities or NaNs, and the
sign is the top bit. A code with exponent field 0 is subnormal, with value (M / 2^m) * 2^(1 - bias); any other code has
value (1 + M / 2^m) * 2^(E - bias). The 64 codes of each format are the rows. Re-encoding a decoded value gives the code
back, since every value is representable and the rounding is the identity. Each row holds the value and the re-encoded
code of E2M3, then of E3M2: (64, 4), float64, exact.
"""

import numpy as np

E2M3 = (2, 3, 1)  # (exponent bits, mantissa bits, bias)
E3M2 = (3, 2, 3)


def decode(fields: tuple[int, int, int], code: int) -> float:
    """The value of one 6-bit code of the format `fields`, sign bit first; the code 32 is -0.0 in both formats."""
    exponent_bits, mantissa_bits, bias = fields
    sign = -1.0 if code >> (exponent_bits + mantissa_bits) else 1.0
    exponent = (code >> mantissa_bits) & ((1 << exponent_bits) - 1)
    mantissa = code & ((1 << mantissa_bits) - 1)
    scale = 2.0 ** (1 - bias) if exponent == 0 else 2.0 ** (exponent - bias)
    fraction = mantissa / (1 << mantissa_bits) if exponent == 0 else 1 + mantissa / (1 << mantissa_bits)
    return sign * fraction * scale


def reference(codes: np.ndarray) -> np.ndarray:
    """The value and the re-encoded code of each code in E2M3, then in E3M2: (codes, 4), float64."""
    return np.array(
        [[decode(E2M3, code), code, decode(E3M2, code), code] for code in codes.tolist()],
        np.float64,
    )
