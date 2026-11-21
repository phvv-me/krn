import numpy as np

from ...frontend.tensor import Tensor
from ._airy_zeros_nodes import _airy_zeros_nodes
from .launch_rule import launch_rule


def bi_zeros(nt: int, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """The first nt zeros of Bi and of Bi', and the values Bi at the zeros of Bi' and Bi' at the zeros of Bi, in
    scipy's order: (b, b', Bi(b'), Bi'(b))."""
    return launch_rule(_airy_zeros_nodes, nt, dtype, device, 2.0)
