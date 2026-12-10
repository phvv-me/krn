"""NVFP4 GEMV, GPU MODE's `nvfp4_gemv`: out[l, i] = sum over k of a[l, i, k] sa[l, i, k // 16] b[l, k] sb[l, k // 16].

`a` and `b` hold two E2M1 codes a byte along k, the even k in the low nibble (torch's float4_e2m1fn_x2). kbench draws
the scales as float32 and `e4m3` rounds them to the problem's E4M3 scales, for the reference and for every version
before its timed call. The reference decodes the codes with ml_dtypes, sums each block of 16 products in float32, which
is exact (each product is a multiple of 1/4 below 36), and scales and sums the blocks in float64.
"""

import ml_dtypes
import numpy as np

BLOCK = 16
E2M1 = np.arange(16, dtype=np.uint8).view(ml_dtypes.float4_e2m1fn).astype(np.float32)
ROWS = 1024  # the rows of `a` the reference decodes at a time


def blocked(scales: np.ndarray) -> np.ndarray:
    """(l, rows, runs) scales in cuBLAS's block-scaling layout, (l, rows / 128, runs / 4, 32, 4, 4): 512-byte tiles of
    128 rows and 4 runs, row 32 j + i at [i, j], the rows padded to 128 and the runs to 4 with zero scales."""
    batch, rows, runs = scales.shape
    tiles, steps = -(-rows // 128), -(-runs // 4)
    padded = np.zeros((batch, 128 * tiles, 4 * steps), scales.dtype)
    padded[:, :rows, :runs] = scales
    return padded.reshape(batch, tiles, 4, 32, steps, 4).transpose(0, 1, 4, 3, 2, 5).copy()


def e4m3(scales: np.ndarray) -> np.ndarray:
    return scales.astype(ml_dtypes.float8_e4m3fn)


def reference(a: np.ndarray, b: np.ndarray, sa: np.ndarray, sb: np.ndarray) -> np.ndarray:
    """The (l, m) products in float64."""
    batch, rows, half = a.shape
    runs = 2 * half // BLOCK
    vector = _values(b).reshape(batch, 1, runs, BLOCK)
    vector_scales = e4m3(sb).astype(np.float64)[:, None]
    out = np.empty((batch, rows))
    for start in range(0, rows, ROWS):
        part = slice(start, start + ROWS)
        sums = (_values(a[:, part]).reshape(batch, -1, runs, BLOCK) * vector).sum(-1)
        out[:, part] = (sums * e4m3(sa[:, part]).astype(np.float64) * vector_scales).sum(-1)
    return out


def _values(codes: np.ndarray) -> np.ndarray:
    return E2M1[np.stack([codes & 15, codes >> 4], axis=-1).reshape(*codes.shape[:-1], -1)]
