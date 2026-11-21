import numpy as np

from ...frontend.tensor import Tensor
from ._angular import _angular


def pro_ang1(m: int, n: int, c, x, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor]:
    """The prolate angular function S(m, n, c, x) and its derivative in x at each element of the broadcast of c and x,
    as scipy.special.pro_ang1(m, n, c, x), returned flat. NaN outside the validated region (module docstring)."""
    return _angular(m, n, c, x, 1.0, dtype, device)
