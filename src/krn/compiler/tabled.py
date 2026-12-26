import math
from bisect import bisect_right
from collections.abc import Callable
from functools import cache

import numpy as np

from ..quantization import E2M1, E2M3, E3M2, E4M3FN, E4M3FNUZ, E5M2, E5M2FNUZ, E8M0, FloatFormat, Special
from .dtypes import Dtype, fp
from .ir import TABLE_PREFIX

TABLED: dict[Dtype, FloatFormat] = {
    fp(4, 3): E4M3FN,
    fp(5, 2): E5M2,
    fp(2, 3): E2M3,
    fp(3, 2): E3M2,
    fp(2, 1): E2M1,
    fp(4, 3, fnuz=True): E4M3FNUZ,
    fp(5, 2, fnuz=True): E5M2FNUZ,
    fp(8, 0, signed=False): E8M0,
    fp(3, 4): FloatFormat(3, 4),
}


def _expit(x: float) -> float:
    return 1.0 / (1.0 + np.exp(-x))


def _gelu(x: float) -> float:
    """x times the standard normal distribution at x, the exact Gaussian form."""
    return 0.5 * x * math.erfc(-x / math.sqrt(2.0))


_NUMPY = (
    "sqrt cbrt square exp exp2 expm1 log log2 log10 log1p sin cos tan asin acos atan sinh cosh tanh asinh acosh atanh "
    "floor ceil trunc rint deg2rad rad2deg radians degrees"
)
UNARY: dict[str, Callable[[float], float]] = {name: getattr(np, name) for name in _NUMPY.split()} | {
    "recip": np.reciprocal,
    "rsqrt": lambda x: 1.0 / np.sqrt(x),
    "sign": lambda x: x if x == 0 else np.sign(x),
    "exp10": lambda x: np.power(10.0, x),
    "nearbyint": np.rint,
    "round": np.rint,
    "erf": math.erf,
    "erfc": math.erfc,
    "expit": _expit,
    "sigmoid": _expit,
    "relu": lambda x: np.maximum(x, 0.0),
    "softplus": lambda x: np.logaddexp(0.0, x),
    "silu": lambda x: x * _expit(x),
    "gelu": _gelu,
}
SELECTING = frozenset(
    {"clip", "where", "replace_eq", "replace_ne", "replace_lt", "replace_le", "replace_gt", "replace_ge"}
)


def encode(fmt: FloatFormat, value: float) -> int:
    """The code of the float of `fmt` nearest `value`, a tie to the even code."""
    sizes = fmt.table[: 1 << (fmt.bits - 1)]
    largest = max(code for code, size in enumerate(sizes) if math.isfinite(size))
    sign, fnuz = 1 << (fmt.bits - 1), fmt.special is Special.FNUZ
    if value != value:
        return sign if fnuz else max((code for code, size in enumerate(sizes) if size != size), default=largest)
    size = abs(float(value))
    below = min(bisect_right(sizes, size, 0, largest + 1) - 1, largest)
    above = min(below + 1, largest)
    low, high = size - sizes[below], sizes[above] - size
    code = below if low < high or (low == high and below % 2 == 0) or size >= sizes[largest] else above
    negative = math.copysign(1.0, value) < 0 and not (fnuz and code == 0)
    return code | sign if negative else code


@cache
def table(dtype: Dtype, name: str) -> bytes | None:
    """The table of the function `name` over every code of `dtype`, or None where it has none."""
    fmt, function = TABLED.get(dtype), UNARY.get(name)
    if fmt is None or fmt.special is Special.FNU or function is None:
        return None
    with np.errstate(all="ignore"):
        return bytes(encode(fmt, float(function(np.float64(value)))) for value in fmt.table)


def intrinsic(bits: int, data: bytes) -> str:
    """The name of the intrinsic that reads `data` by the codes of its operands, each of `bits` bits."""
    return f"{TABLE_PREFIX}{bits}.{data.hex()}"
