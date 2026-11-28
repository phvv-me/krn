from ...frontend.kernel import kernel
from .sqrt import sqrt


@kernel
def rms(x, axis=-1, keepdims=False, eps=0.0):
    """The root mean square of a float tile over `axis`, `eps` added under the root."""
    return sqrt((x * x).mean(axis=axis, keepdims=keepdims) + eps)
