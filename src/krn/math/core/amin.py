from ...frontend.kernel import kernel


@kernel
def amin(x, axis=-1, keepdims=False):
    """NumPy's `amin`: the smallest lane of a tile over `axis`. `math.min` is the elementwise minimum of operands."""
    return x.min(axis=axis, keepdims=keepdims)
