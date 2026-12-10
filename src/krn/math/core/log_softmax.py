from ._base import kernel


@kernel
def log_softmax(x, axis=-1):
    """x less its largest lane, less the log of the sum of the exponentials of that, along `axis`.

    On a float tile. The largest lane goes first, which is exact, so a line far from zero keeps its digits where
    `x - logsumexp(x)` rounds the line's offset into one float32 (0.004 at 100,000)."""
    return x.log_softmax(axis=axis)
