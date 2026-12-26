from ._base import Tile, fp, kernel


@kernel
def logsumexp[E: fp](x: Tile[E], axis=-1, keepdims=False) -> Tile[E] | E:
    """log(sum(e^x)) of a float tile over `axis`, computed stably about the largest lane."""
    return x.logsumexp(axis=axis, keepdims=keepdims)
