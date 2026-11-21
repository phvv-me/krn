import numpy as np

from ...frontend.tensor import Tensor
from ._checked_order import _checked_order
from ._family_zeros import _family_zeros
from .yn_zeros import yn_zeros


def ynp_zeros(n: int, nt: int, dtype: type = np.float64, device=None) -> Tensor:
    """The first nt positive zeros of Y_n', as scipy.special.ynp_zeros(n, nt). For n = 0, Y_0' = -Y_1."""
    _checked_order("ynp_zeros", n)
    if n == 0:
        return yn_zeros(1, nt, dtype, device)
    return _family_zeros(n, 2, nt, dtype, device)
