from ...frontend.kernel import kernel


@kernel
def var(x, axis=-1, keepdims=False):
    """NumPy's `var` of a float tile over `axis`: the mean square distance from the mean, divided by the count."""
    moved = x - x.mean(axis=axis, keepdims=True)
    return (moved * moved).mean(axis=axis, keepdims=keepdims)
