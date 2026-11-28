import numpy as np

from ...frontend.tensor import Tensor
from ._characteristic import _characteristic


def mathieu_a(m: int, q, dtype: type = np.float64, device=None) -> Tensor:
    """The characteristic value a_m(q) at each q of an array, as scipy.special.mathieu_a(m, q), for integer m >= 0: the
    cosine basis with base 0 (m even, n = m/2) or base 1 with the +q shift (m odd, n = (m - 1)/2). NaN for q > 80 or
    m > 21."""
    if m < 0:
        raise ValueError(f"mathieu_a needs an order m >= 0, got m = {m}")
    if m % 2 == 0:
        return _characteristic(q, 0.0, 1.0, 0.0, m // 2, dtype, device)
    return _characteristic(q, 1.0, 0.0, 1.0, (m - 1) // 2, dtype, device)
