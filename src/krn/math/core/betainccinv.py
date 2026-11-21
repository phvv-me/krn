from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp
from ._invert_beta import _invert_beta


@operation
def betainccinv[F: fp](a: F, b: F, y: F) -> F:
    """The x in [0, 1] with betaincc(a, b, x) = y, the inverse of betaincc in x, for a > 0, b > 0 and 0 <= y <= 1; any
    other argument gives NaN. Solved by _invert_beta on the smaller of y and 1 - y, as betaincinv; zero maps to one and
    one to zero. Measured against scipy float64 on the study's sample: 40 units in float64 on neon, and 44 and 43 units
    in float32 on apple_m4 and neon; at the float32 worst input, betainc's own bias sets the error."""
    solved = _invert_beta(a, b, y, a * 0.0)
    value = math.where(y == 0.0, y * 0.0 + 1.0, math.where(y == 1.0, y * 0.0, solved))
    return math.where((a > 0.0) and (b > 0.0) and (y >= 0.0) and (y <= 1.0), value, math.nan)
