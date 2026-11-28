import numpy as np

from ...frontend.tensor import Tensor
from ._spheroidal_characteristic import _characteristic


def pro_cv(m: int, n: int, c, dtype: type = np.float64, device=None) -> Tensor:
    """The prolate characteristic value cv(m, n, c) at each c of an array, as scipy.special.pro_cv(m, n, c), returned
    flat. NaN outside the validated region (module docstring)."""
    return _characteristic(m, n, c, 1.0, dtype, device)
