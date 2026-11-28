from ... import kernel


@kernel
def origin(x, axis=-1, keepdims=False):
    """No center: each value stays where it is, a zero of the row's own type."""
    return x.dtype(0)


@kernel
def unit(x, axis=-1, keepdims=False):
    """No scale: each moved value is kept as it is, a one of the row's own type."""
    return x.dtype(1)
