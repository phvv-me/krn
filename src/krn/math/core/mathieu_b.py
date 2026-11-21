import numpy as np

from ...frontend.tensor import Tensor
from ._characteristic import _characteristic


def mathieu_b(m: int, q, dtype: type = np.float64, device=None) -> Tensor:
    """The characteristic value b_m(q) at each q of an array, as scipy.special.mathieu_b(m, q), for integer m >= 1: the
    sine basis with base 2 (m even, n = m/2 - 1) or base 1 with the -q shift (m odd, n = (m - 1)/2). NaN for q > 80 or
    m > 21."""
    if m < 1:
        raise ValueError(f"mathieu_b needs an order m >= 1, got m = {m}")
    if m % 2 == 0:
        return _characteristic(q, 2.0, 0.0, 0.0, m // 2 - 1, dtype, device)
    return _characteristic(q, 1.0, 0.0, -1.0, (m - 1) // 2, dtype, device)
