import numpy as np

from ._base import Tensor
from .functions import _airy_zeros_nodes, launch_rule


def ai_zeros(nt: int, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """The first nt zeros of Ai and of Ai', and the values Ai at the zeros of Ai' and Ai' at the zeros of Ai, in scipy's
    order: (a, a', Ai(a'), Ai'(a)), with a the zeros of Ai, a' those of Ai', and k = 1 the zero nearest the origin."""
    return launch_rule(_airy_zeros_nodes, nt, dtype, device, 0.0)
