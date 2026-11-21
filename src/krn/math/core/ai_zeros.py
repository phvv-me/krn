"""The real zeros of the Airy and Bessel functions of scipy.special, as host functions that return device tensors.
Each zero is found from a start by a few steps on the function itself: Newton on the Airy functions (airy), and secant
steps on the Bessel functions of this package (jv, yv). The start is McMahon's asymptotic expansion, or Olver's for the
first zeros of large order, where McMahon's is not asymptotic. Each family is a kernel with one item per zero; the item
index is read from a carrier array of length nt, so the returned arrays take their shape from it.

The complex-valued zero functions of scipy.special (erf_zeros, fresnel_zeros, fresnelc_zeros, fresnels_zeros) are not
real and are outside krn's real surface."""

import numpy as np

from ...frontend.tensor import Tensor
from ._airy_zeros_nodes import _airy_zeros_nodes
from .launch_rule import launch_rule


def ai_zeros(nt: int, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """The first nt zeros of Ai and of Ai', and the values Ai at the zeros of Ai' and Ai' at the zeros of Ai, in
    scipy's order: (a, a', Ai(a'), Ai'(a)), with a the zeros of Ai, a' those of Ai', and k = 1 the zero nearest the
    origin. Newton from McMahon's start."""
    return launch_rule(_airy_zeros_nodes, nt, dtype, device, 0.0)
