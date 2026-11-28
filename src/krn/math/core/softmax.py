from ...frontend.kernel import kernel
from .exp import exp


@kernel
def softmax(x, axis=-1):
    """exp(x - max) over its sum along `axis`, of a float tile: the weights of each line, summing to one."""
    weights = exp(x - x.max(axis=axis, keepdims=True))
    return weights / weights.sum(axis=axis, keepdims=True)
