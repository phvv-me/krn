from ...frontend.kernel import kernel


@kernel
def ptp(x, axis=-1, keepdims=False):
    """NumPy's `ptp`, peak to peak: the largest lane of a tile over `axis` less its smallest."""
    return x.max(axis=axis, keepdims=keepdims) - x.min(axis=axis, keepdims=keepdims)
