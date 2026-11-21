import numpy as np

from ...frontend.tensor import Tensor
from ._checked_order import _checked_order
from ._family_zeros import _family_zeros


def yn_zeros(n: int, nt: int, dtype: type = np.float64, device=None) -> Tensor:
    """The first nt positive zeros of the Bessel function of the second kind Y_n, as scipy.special.yn_zeros(n, nt)."""
    _checked_order("yn_zeros", n)
    return _family_zeros(n, 0, nt, dtype, device)
