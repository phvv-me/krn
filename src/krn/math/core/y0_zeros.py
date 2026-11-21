import numpy as np

from ...frontend.tensor import Tensor
from ._bessel_zeros_pair_nodes import _bessel_zeros_pair_nodes
from ._settle_tolerance import _settle_tolerance
from .launch_rule import launch_rule


def y0_zeros(nt: int, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor]:
    """The first nt zeros of Y_0 and the values Y_1 at them, as scipy.special.y0_zeros(nt) (real zeros: its complex
    form is not offered)."""
    return launch_rule(_bessel_zeros_pair_nodes, nt, dtype, device, 0.0, 0.0, 1.0, 0.0, _settle_tolerance(dtype))
