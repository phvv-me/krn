import numpy as np

from ...frontend.tensor import Tensor
from ._periodic import _periodic


def mathieu_sem(m: int, q: float, x, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor]:
    """The odd periodic Mathieu function sem(m, q, x) and its derivative in x (radians), at each x of an array given
    in degrees, as scipy.special.mathieu_sem(m, q, x). Normalised as scipy: the integral over [0, 2 pi] of its square
    is pi. NaN outside the validated region (module docstring)."""
    if m < 1:
        raise ValueError(f"mathieu_sem needs an order m >= 1, got m = {m}")
    x_radians = np.asarray(x, dtype=np.float64) * np.pi / 180.0
    if m % 2 == 0:
        return _periodic(x_radians, q, 2.0, 0.0, 0.0, m // 2 - 1, 1.0, m, dtype, device)
    return _periodic(x_radians, q, 1.0, 0.0, -1.0, (m - 1) // 2, 1.0, m, dtype, device)
