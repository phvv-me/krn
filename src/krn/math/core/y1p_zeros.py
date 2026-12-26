import numpy as np

from ._base import Tensor
from ._bessel_zeros_pair_nodes import _bessel_zeros_pair_nodes
from .functions import _settle_tolerance, launch_rule


def y1p_zeros(nt: int, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor]:
    """The first nt zeros of Y_1' and the values Y_1 at them, as scipy.special.y1p_zeros(nt)."""
    return launch_rule(_bessel_zeros_pair_nodes, nt, dtype, device, 1.0, 2.0, 1.0, 0.0, _settle_tolerance(dtype))
