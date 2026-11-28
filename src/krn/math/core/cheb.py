from collections.abc import Sequence

from ._base import fp, intercepted_by_capture, operation


@operation
def cheb[F: fp](x: F, c: Sequence[float]) -> F:
    """The Chebyshev series c[0] T0(x) + ... + c[n] Tn(x), as numpy's chebval."""
    intercepted_by_capture("krn.math.cheb")
