import numpy as np

from ...frontend.tensor import Tensor
from ._checked_order import _checked_order
from ._family_zeros import _family_zeros
from .jn_zeros import jn_zeros


def jnp_zeros(n: int, nt: int, dtype: type = np.float64, device=None) -> Tensor:
    """The first nt positive zeros of J_n', as scipy.special.jnp_zeros(n, nt). For n = 0, J_0' = -J_1, so the zeros are
    those of J_1 (the zero at the origin is not counted)."""
    _checked_order("jnp_zeros", n)
    if n == 0:
        return jn_zeros(1, nt, dtype, device)
    return _family_zeros(n, 1, nt, dtype, device)
