import numpy as np

from ._base import Tensor
from ._family_zeros import _family_zeros
from .functions import _checked_order


def jn_zeros(n: int, nt: int, dtype: type = np.float64, device=None) -> Tensor:
    """The first nt positive zeros of the Bessel function of the first kind J_n, as scipy.special.jn_zeros(n, nt):
    ascending, from McMahon's or Olver's start and secant steps on J_n. Requires an integer order n >= 0."""
    _checked_order("jn_zeros", n)
    return _family_zeros(n, 3, nt, dtype, device)
