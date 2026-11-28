from ...frontend.kernel import kernel


@kernel
def logsumexp(x, axis=-1, keepdims=False):
    """log(sum(e^x)) of a float tile over `axis`, computed stably about the largest lane."""
    return x.logsumexp(axis=axis, keepdims=keepdims)
