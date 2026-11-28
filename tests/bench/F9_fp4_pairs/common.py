"""Correctness folder F9 (fp4 pairs): the two E2M1 codes packed in each byte, decoded in closed form, no library.

The OCP Microscaling Formats (MX) Specification v1.0 defines the FP4 element format E2M1: one sign bit, two exponent
bits with bias 1 and one mantissa bit. A code with exponent field 0 is subnormal, with value M * 0.5; any other code has
value (1 + M / 2) * 2^(E - 1). The magnitudes are therefore 0, 0.5, 1, 1.5, 2, 3, 4 and 6, and the sign bit gives their
negatives, so code 8 is -0.0. A byte packs two codes with the low nibble first, the element 2k in the low nibble and
2k + 1 in the high nibble, the layout of torch's float4_e2m1fn_x2 and of krn's Storage.X2. Each row holds the value of
the low nibble and of the high nibble: (256, 2), float64, exact.
"""

import numpy as np


def e2m1(code: int) -> float:
    """The value of one 4-bit E2M1 code, sign bit first; code 8 is -0.0."""
    sign = -1.0 if code >> 3 else 1.0
    exponent, mantissa = (code >> 1) & 3, code & 1
    magnitude = mantissa * 0.5 if exponent == 0 else (1 + mantissa / 2) * 2.0 ** (exponent - 1)
    return sign * magnitude


def reference(codes: np.ndarray) -> np.ndarray:
    """The low-nibble and high-nibble values of each byte: shape (bytes, 2), float64."""
    return np.array([[e2m1(byte & 0xF), e2m1(byte >> 4)] for byte in codes.tolist()], np.float64)
