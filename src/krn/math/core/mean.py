from ._base import Tile, fp, kernel


@kernel
def mean[E: fp](x: Tile[E], axis=-1, keepdims=False) -> Tile[E] | E:
    """NumPy's `mean` of a float tile over `axis`, of its valid lanes, accumulated in f32 for floats of 32 bits or
    fewer."""
    return x.mean(axis=axis, keepdims=keepdims)
