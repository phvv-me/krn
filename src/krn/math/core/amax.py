from ...frontend.kernel import kernel


@kernel
def amax(x, axis=-1, keepdims=False):
    """NumPy's `amax`: the largest lane of a tile over `axis`. `math.max` is the elementwise maximum of operands."""
    return x.max(axis=axis, keepdims=keepdims)
