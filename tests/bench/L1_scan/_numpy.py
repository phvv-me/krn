"""KernelBench level 1, the scans along rows in NumPy."""

import numpy as np
from kbench import setup


def cumprod_rows(x: np.ndarray) -> np.ndarray:
    return np.cumprod(x, axis=1)


def cumsum_reverse(x: np.ndarray) -> np.ndarray:
    return np.cumsum(x[:, ::-1], axis=1)[:, ::-1]


def cumsum_exclusive(x: np.ndarray) -> np.ndarray:
    inclusive = np.cumsum(x, axis=1)
    return np.concatenate([np.zeros((x.shape[0], 1), x.dtype), inclusive[:, :-1]], axis=1)


def masked_cumsum(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return np.cumsum(x * (mask >= 0.5), axis=1)


VERSIONS = {
    "L1_090_cumprod": cumprod_rows,
    "L1_091_cumsum_reverse": cumsum_reverse,
    "L1_092_cumsum_exclusive": cumsum_exclusive,
    "L1_093_masked_cumsum": masked_cumsum,
}


@setup
def check(data, bench):
    data.check(bench(VERSIONS[data.problem])(*data.inputs))
