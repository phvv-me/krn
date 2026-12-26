import numpy as np

from ._base import Tensor
from ._family_zeros import _family_zeros
from .functions import _checked_order


def yn_zeros(n: int, nt: int, dtype: type = np.float64, device=None) -> Tensor:
    """The first nt positive zeros of the Bessel function of the second kind Y_n, as scipy.special.yn_zeros(n, nt)."""
    _checked_order("yn_zeros", n)
    return _family_zeros(n, 0, nt, dtype, device)
