import numpy as np


def _pcf_bounds(dtype: type) -> tuple:
    if dtype is np.float64:
        return dtype(6.5), dtype(16.0), dtype(-2.5), dtype(8.0)
    return dtype(5.0), dtype(12.0), dtype(0.0), dtype(8.0)
