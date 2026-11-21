import numpy as np

from ...frontend.tensor import Tensor
from ._angular import _angular


def obl_ang1(m: int, n: int, c, x, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor]:
    """The oblate angular function and its derivative in x, as scipy.special.obl_ang1(m, n, c, x). NaN outside the
    validated region (module docstring)."""
    return _angular(m, n, c, x, -1.0, dtype, device)
