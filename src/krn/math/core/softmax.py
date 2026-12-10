from ._base import kernel
from .exp import exp
from .fma import fma


@kernel
def softmax(x, axis=-1):
    """exp(x - max) over its sum along `axis`, of a float tile: the weights of each line, summing to one.

    Each weight times the sum's reciprocal is corrected by two fused multiply-adds (Markstein): the correctly rounded
    quotient wherever it is at least 2**-102, without a divide an element. Below that the remainder leaves the normal
    range and a quotient can miss by an ulp."""
    weights = exp(x - x.max(axis=axis, keepdims=True))
    total = weights.sum(axis=axis, keepdims=True)
    inverse = 1.0 / total
    first = weights * inverse
    return fma(fma(first, -total, weights), inverse, first)
