import numpy as np

from ...frontend.tensor import Tensor
from ._angular_given import _angular_given


def obl_ang1_cv(m: int, n: int, c, cv, x, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor]:
    """The oblate angular function with the characteristic value cv given, as scipy.special.obl_ang1_cv(m, n, c,
    cv, x)."""
    return _angular_given(m, n, c, cv, x, -1.0, dtype, device)
