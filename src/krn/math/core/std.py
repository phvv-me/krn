from ...frontend.kernel import kernel
from .sqrt import sqrt
from .var import var


@kernel
def std(x, axis=-1, keepdims=False, eps=0.0):
    """NumPy's `std` of a float tile over `axis`, `eps` added under the root as a layer norm adds it."""
    return sqrt(var(x, axis, keepdims) + eps)
