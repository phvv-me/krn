import numpy as np

from ...frontend.tensor import Tensor
from .jn_zeros import jn_zeros
from .jnp_zeros import jnp_zeros
from .yn_zeros import yn_zeros
from .ynp_zeros import ynp_zeros


def jnyn_zeros(n: int, nt: int, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """The zeros of J_n, J_n', Y_n and Y_n', in scipy's order: (jn_zeros, jnp_zeros, yn_zeros, ynp_zeros)."""
    return (
        jn_zeros(n, nt, dtype, device),
        jnp_zeros(n, nt, dtype, device),
        yn_zeros(n, nt, dtype, device),
        ynp_zeros(n, nt, dtype, device),
    )
