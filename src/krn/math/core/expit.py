from ... import math
from ..._internals.forms import Unary
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@Unary
@operation
def expit[F: fp](x: F) -> F:
    """The logistic function 1 / (1 + exp(-x)), the inverse of logit; it is 0 and 1 in the far tails. Measured on
    apple_m4 in float32 against scipy float64: max relative error 1.6e-7 (the test bound is 5e-7)."""
    positive = 1.0 / (1.0 + math.exp(-x))
    negative = math.exp(x) / (1.0 + math.exp(x))  # no sum of 1 and a large term, which would round away digits
    return math.where(x < 0.0, negative, positive)
