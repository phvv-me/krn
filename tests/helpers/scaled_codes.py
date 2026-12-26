"""The values that rows keep in block-scaled codes, by NumPy and ml_dtypes alone."""

import ml_dtypes
import numpy as np


def rounded(x: np.ndarray, bits: int, scaling: str, *, block: int = 32) -> np.ndarray:
    """The values a row keeps in MX blocks of `block`, or in NVFP4's blocks of 16. The scale covers the peak."""
    if block != 32 and (block, bits, scaling) != (16, 4, "cover"):
        raise ValueError("16-element blocks require NVFP4 cover scaling")
    maximum, dtype = (6, ml_dtypes.float4_e2m1fn) if bits == 4 else (448, ml_dtypes.float8_e4m3fn)
    padded = np.pad(x.astype(np.float64), ((0, 0), (0, -x.shape[1] % block)))
    blocks = padded.reshape(len(x), -1, block)
    peak = np.abs(blocks).max(axis=-1, keepdims=True)
    exponent = np.where(peak == 0, 0, np.frexp(peak)[1] - maximum.bit_length())
    scale = np.exp2(np.maximum(-127, exponent).astype(np.float64))
    if scaling == "cover":
        scale *= np.where(peak > maximum * scale, 2, 1)
    if block == 16:
        scale = np.clip(scale, 2**-9, 448)
    codes = np.clip(blocks / scale, -maximum, maximum).astype(dtype)
    return (codes.astype(np.float64) * scale).reshape(padded.shape)[:, : x.shape[1]]
