from ...frontend.kernel import kernel


@kernel
def log_softmax(x, axis=-1):
    """x less the log of the sum of its exponentials along `axis`, of a float tile: the log of `softmax`."""
    return x - x.logsumexp(axis=axis, keepdims=True)
