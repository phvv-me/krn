"""GPU MODE problem 4, Grayscale: the luma of RGB pixels, computed in float64."""

import numpy as np


def reference(rgb: np.ndarray) -> np.ndarray:
    """0.299 r + 0.587 g + 0.114 b in float64, the ITU-R BT.601 weights."""
    v = rgb.astype(np.float64)
    return v[:, 0] * 0.299 + v[:, 1] * 0.587 + v[:, 2] * 0.114
