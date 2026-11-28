from ...frontend.kernel import kernel


@kernel
def mean(x, axis=-1, keepdims=False):
    """NumPy's `mean` of a float tile over `axis`, of its valid lanes, accumulated in f32 for floats of 32 bits or
    fewer."""
    return x.mean(axis=axis, keepdims=keepdims)
