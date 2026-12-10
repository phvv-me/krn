"""NumPy rounds every binary16 pattern in five modes, preserving the sign of each zero result."""

import numpy as np
from kbench import setup


def rounded(values: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore"):  # the input includes every signaling NaN
        x = values.astype(np.float32)
        away = np.copysign(np.floor(np.abs(x) + 0.5), x)
        return np.stack([np.floor(x), np.ceil(x), np.trunc(x), np.round(x), away], axis=1)


@setup
def check(data, bench):
    (codes,) = data.inputs
    data.check(bench(rounded)(codes.view(np.float16)))
