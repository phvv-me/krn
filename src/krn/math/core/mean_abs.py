from ...frontend.kernel import kernel
from .abs import abs


@kernel
def mean_abs(x, axis=-1, keepdims=False):
    """The mean magnitude of a float tile over `axis`."""
    return abs(x).mean(axis=axis, keepdims=keepdims)
