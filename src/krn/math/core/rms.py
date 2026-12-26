from ._base import Tile, fp, kernel
from .sqrt import sqrt


@kernel
def rms[E: fp](x: Tile[E], axis=-1, keepdims=False, eps=0.0) -> Tile[E] | E:
    """The root mean square of a float tile over `axis`, `eps` added under the root."""
    return sqrt((x * x).mean(axis=axis, keepdims=keepdims) + eps)
