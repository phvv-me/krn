import numpy as np

from ...frontend.tensor import Tensor
from ._periodic import _periodic


def mathieu_cem(m: int, q: float, x, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor]:
    """The even periodic Mathieu function cem(m, q, x) and its derivative in x (radians), at each x of an array given
    in degrees, as scipy.special.mathieu_cem(m, q, x). Normalised as scipy: the integral over [0, 2 pi] of its square
    is pi. NaN outside the validated region (module docstring)."""
    if m < 0:
        raise ValueError(f"mathieu_cem needs an order m >= 0, got m = {m}")
    x_radians = np.asarray(x, dtype=np.float64) * np.pi / 180.0
    if m % 2 == 0:
        return _periodic(x_radians, q, 0.0, 1.0, 0.0, m // 2, 0.0, m, dtype, device)
    return _periodic(x_radians, q, 1.0, 0.0, 1.0, (m - 1) // 2, 0.0, m, dtype, device)
